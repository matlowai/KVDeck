/**
 * KVDeck Studio v2 — Door 1 Immersive Voice Stage Controller
 *
 * Manages Direct Neural Audio WS, 16 kHz / 20 ms mic capture, 3-mode Echo Guard,
 * epoch-safe speaker playback, Test Voice Output, and the calm 3-slot Pipeline Pill.
 */
import { createAvatarHost } from "./avatar_host.js";
import {
  DBFS_FLOOR,
  DEFAULT_ECHO_TAIL_MS,
  DEFAULT_MAX_TOKENS,
  api,
  connectDirectAudioWs,
  createEpochSafeAudioReceiver,
  createMicPcm16Streamer,
  evaluateEchoGuard,
  float32ToPcm16Bytes,
  formatAecStatusBadge,
  linearRmsToDbfs,
} from "../api.js";
import { renderNeuralXrayStripHtml, shouldShowNeuralXray } from "./neural_xray.js";
import { renderVoicePipelinePill } from "./pipeline_topology.js";
import { pickGreeting } from "./voice_greetings.js";
import { createTakeRecorder } from "./voice_takes.js";
import { createVoicePerformer, createVoiceRack } from "./voice_rack.js";
import {
  DEFAULT_VOICE_GREETING_MODE,
  DEFAULT_VOICE_GREETING_TEXT,
  setShowVoiceTranscript,
} from "./theme_manager.js";
import {
  TIER0_CHECK_SUBTITLE,
  resolveVoiceOrbPresentation,
  showToast,
} from "./utils.js";

export function formatVoiceLiveMeterLabel({
  micMuted = false,
  micPermissionDenied = false,
  micActive = false,
  speechDetected = false,
  micDbfs = DBFS_FLOOR,
} = {}) {
  if (micPermissionDenied) return "Mic unavailable · permission required";
  if (micMuted) return "Mic muted";
  const roundedDb = Math.round(Number.isFinite(Number(micDbfs)) ? Number(micDbfs) : DBFS_FLOOR);
  if (speechDetected) return `Speech detected · ${roundedDb} dB`;
  if (micActive) return `Mic live · ${roundedDb} dB`;
  return `Mic standby · ${roundedDb} dB`;
}

export function createVoiceStageController({
  state,
  onAppendVoiceTurn,
  cockpitClient, onCockpitEvent,
  onOpenPipelineSettings,
  onDiagnosticsChanged,
  onMicMeterChanged,
  onAecStatusChanged,
  onShowVoiceTranscriptChanged,
}) {
  const $ = (id) => document.getElementById(id);
  let lastAecUiSyncMs = 0;
  let lastAecBadgeText = "";

  let avatarHost = null;
  let voiceRack = null;
  const performer = createVoicePerformer({ onAct: (trick, kind) => { avatarHost?.play(trick); voiceRack?.flash(kind); } });
  let takes = null;
  let takeSource = null;
  async function startTakes() {
    if (!state.recordTakes || !takeSource) return;
    takes ||= createTakeRecorder({ send: (take) => api.saveVoiceTake(take) });
    await takes.attach(...takeSource);
  }
  function showAvatar() {
    const orb = $("voice-orb");
    if (!orb) return;
    avatarHost ||= createAvatarHost({
      orb,
      bar: $("voice-avatar-bar"),
      getVoice: () => {
        const r = state.audioReceiver;
        return r ? { active: r.getSpeakerState().speakerActive, level: r.getOutputLevel() } : null;
      },
      rack: (voiceRack = createVoiceRack({ panel: $("voice-rack"), performer, replay: () => state.audioReceiver?.replayLast() })),
    });
    avatarHost.show();
  }

  function ensureAudioReceiver() {
    if (state.audioReceiver) return state.audioReceiver;
    state.audioReceiver = createEpochSafeAudioReceiver({
      defaultSampleRate: 24000,
      echoTailMs: DEFAULT_ECHO_TAIL_MS,
      enableSpeakerOutput: true,
      character: performer,
      onPlaybackLeft: (ms, epoch) => {
        if (state.voiceSessionReady?.accepts_playback_left && state.audioWs?.readyState === 1) {
          state.audioWs.send(JSON.stringify({ type: "playback_left", ms, epoch }));
        }
      },
      takeRecorder: {
        // Only when the server says it is recording takes (KVLINK_RECORD_VOICE=1).
        attach: (ctx, node) => { takeSource = [ctx, node]; return startTakes(); },
        piece: (p) => takes?.piece(p),
        idle: () => takes?.idle(),
        finish: (why) => takes?.finish(why),
      },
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

  function unlockSpeaker() {
    return ensureAudioReceiver().unlockSpeaker();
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
    const roundedDb = Math.round(state.micDbfs);
    if ($("mic-rms-fill")) $("mic-rms-fill").style.width = `${Math.round(state.micNormLevel * 100)}%`;
    if ($("mic-peak-hold")) {
      $("mic-peak-hold").style.left = `${Math.min(98, Math.round(state.micPeakNorm * 100))}%`;
      $("mic-peak-hold").style.opacity = state.micPeakNorm > 0.02 ? "0.95" : "0";
    }
    if ($("mic-dbfs-label")) $("mic-dbfs-label").textContent = `${roundedDb} dB`;
    const liveMeter = $("voice-live-meter");
    if (liveMeter) {
      liveMeter.classList.toggle("is-speech", speechNow && !state.micPermissionDenied);
      liveMeter.classList.toggle("is-warning", Boolean(state.micPermissionDenied));
      liveMeter.textContent = formatVoiceLiveMeterLabel({
        micMuted: state.micMuted,
        micPermissionDenied: state.micPermissionDenied,
        micActive: state.micActive,
        speechDetected: speechNow,
        micDbfs: state.micDbfs,
      });
    }
    onMicMeterChanged?.(state.micNormLevel, state.micDbfs);
  }

  function renderVoiceLiveFeed() {
    const enabled = state.showVoiceTranscript !== false;
    const toggleBtn = $("btn-voice-transcript-toggle");
    if (toggleBtn) {
      toggleBtn.classList.toggle("is-active", enabled);
      toggleBtn.setAttribute("aria-pressed", String(enabled));
    }

    const feed = $("voice-live-feed");
    if (!feed) return;
    const thinkTxt = String(state.voiceLiveThinking || "").trim();
    const replyTxt = String(state.voiceLiveText || "").trim();
    const hasContent = Boolean(thinkTxt || replyTxt);

    feed.classList.toggle("is-hidden", !enabled || !hasContent);
    if (!enabled || !hasContent) return;

    const thinkDetails = $("voice-think-disclosure");
    const thinkSummary = $("voice-think-summary");
    const thinkBody = $("voice-think-body");
    const replyEl = $("voice-live-reply");

    if (thinkDetails) {
      thinkDetails.classList.toggle("is-hidden", !thinkTxt);
      if (thinkTxt) {
        const wantOpen = Boolean(state.voiceLiveThinkingOpen);
        if (thinkDetails.open !== wantOpen) {
          thinkDetails.dataset.programmaticToggle = "1";
          thinkDetails.open = wantOpen;
          delete thinkDetails.dataset.programmaticToggle;
        }
      }
    }
    if (thinkSummary && thinkTxt) {
      thinkSummary.textContent =
        state.voiceLiveStreaming && !replyTxt ? "Thinking…" : "Thought process";
    }
    if (thinkBody && thinkTxt && thinkBody.textContent !== thinkTxt) {
      thinkBody.textContent = thinkTxt;
      thinkBody.scrollTop = thinkBody.scrollHeight;
    }
    if (replyEl && replyEl.textContent !== replyTxt) {
      replyEl.textContent = replyTxt;
    }
    feed.scrollTop = feed.scrollHeight;
  }

  function renderVoiceXrayStrip() {
    const host = $("voice-xray-strip");
    if (!host) return;
    const enabled = shouldShowNeuralXray(state);
    host.classList.toggle("is-hidden", !enabled);
    if (!enabled) {
      host.innerHTML = "";
      return;
    }
    host.innerHTML = renderNeuralXrayStripHtml(state.lastEarXray, { compact: true });
  }

  async function syncXrayPreference(effectiveEnabled) {
    const on = Boolean(effectiveEnabled);
    if (state.audioWs && state.audioWs.readyState === 1) {
      try {
        state.audioWs.send(JSON.stringify({ type: "config", include_xray: on }));
      } catch {
        // non-fatal
      }
    }
    try {
      const res = await api.selectChimeraPipeline({ include_xray: on });
      if (res?.topology) state.topology = res.topology;
    } catch {
      // non-fatal if offline
    }
    renderVoiceXrayStrip();
    onDiagnosticsChanged?.();
  }

  function renderVoiceStage() {
    const snap = state.audioReceiver ? state.audioReceiver.getSnapshot() : {};
    const receipt =
      snap.latestProviderReceipt ||
      state.voiceSessionReady?.provider_receipt ||
      state.chimeraStatus?.provider_receipt ||
      null;
    const view = resolveVoiceOrbPresentation({
      capabilities: state.capabilities,
      chimeraStatus: state.chimeraStatus,
      voiceSessionReady: state.voiceSessionReady,
      providerReceipt: receipt,
      topology: state.topology,
      orbState: state.voiceOrbState,
      micMuted: state.micMuted,
      speakerActive: Boolean(snap.speakerActive),
      echoMode: state.echoMode,
      pttPressed: state.pttPressed,
      voiceCaption: state.voiceCaption,
    });

    renderVoicePipelinePill($("voice-pipeline-pill"), state.topology, {
      onOpenSlot: () => onOpenPipelineSettings?.(),
    });

    const orb = $("voice-orb");
    if (orb) {
      orb.className = `voice-orb state-${view.orbClass}${state.speechDetected && !state.micMuted ? " is-speech-detected" : ""}`;
    }
    if ($("voice-state-title")) $("voice-state-title").textContent = view.title;
    if ($("voice-caption")) $("voice-caption").textContent = view.subtitle;
    if ($("voice-honest-note")) $("voice-honest-note").textContent = view.honestNote;
    const liveMeter = $("voice-live-meter");
    if (liveMeter) {
      liveMeter.classList.toggle("is-speech", Boolean(state.speechDetected && !state.micMuted && !state.micPermissionDenied));
      liveMeter.classList.toggle("is-warning", Boolean(state.micPermissionDenied));
      liveMeter.textContent = formatVoiceLiveMeterLabel({
        micMuted: state.micMuted,
        micPermissionDenied: state.micPermissionDenied,
        micActive: state.micActive,
        speechDetected: state.speechDetected,
        micDbfs: state.micDbfs,
      });
    }

    $("btn-voice-mute")?.classList.toggle("is-muted", state.micMuted);
    $("icon-mic-on")?.classList.toggle("is-hidden", state.micMuted);
    $("icon-mic-off")?.classList.toggle("is-hidden", !state.micMuted);

    const pttBtn = $("btn-voice-ptt");
    const isPtt = state.echoMode === "push_to_talk";
    if (pttBtn) {
      pttBtn.classList.toggle("is-hidden", !isPtt);
      pttBtn.classList.toggle("btn-ptt-active", isPtt && state.pttPressed);
      pttBtn.textContent = state.pttPressed ? "Recording… (Release to Send)" : "Hold Space or Press to Talk";
    }
    const pttToggle = $("btn-voice-ptt-toggle");
    if (pttToggle) {
      pttToggle.textContent = isPtt ? "Switch to Auto Mic" : "Switch to Push-to-Talk";
    }
    if ($("audio-echo-mode") && $("audio-echo-mode").value !== state.echoMode) {
      $("audio-echo-mode").value = state.echoMode;
    }
    const pktSel = $("audio-packet-mode");
    const curPkt = state.topology?.voice_packet_mode || state.voicePacketMode || "clean_speech";
    if (pktSel && pktSel.value !== curPkt) {
      pktSel.value = curPkt;
    }
    $("btn-voice-send-turn")?.classList.toggle("is-hidden", !view.showSendTurn);
    const testMouthBtn = $("btn-voice-test-mouth");
    if (testMouthBtn) {
      testMouthBtn.classList.toggle("is-hidden", !view.showTestMouth);
      testMouthBtn.disabled = Boolean(state.testingMouth);
      testMouthBtn.textContent = state.testingMouth ? "Testing Speaker…" : "Test Voice Output";
    }
    const setTestMouthBtn = $("set-test-mouth");
    if (setTestMouthBtn) {
      setTestMouthBtn.disabled = Boolean(state.testingMouth);
      setTestMouthBtn.textContent = state.testingMouth ? "Testing Speaker…" : "Test Voice Output";
    }
    if ($("voice-pairing-meta")) $("voice-pairing-meta").textContent = view.pairing;
    const effortVal = String(
      state.voiceReasoningEffort ||
        state.topology?.voice_reasoning_effort ||
        state.chimeraStatus?.voice_reasoning_effort ||
        "low",
    ).toLowerCase();
    const thinkingSel = $("audio-thinking-mode");
    if (thinkingSel && thinkingSel.value !== effortVal) {
      thinkingSel.value = effortVal;
    }
    const thinkingHint = $("audio-thinking-hint");
    if (thinkingHint) {
      const brainActive = state.topology?.brain?.active || {};
      const offNative = brainActive.thinking_off_supported !== false;
      if (effortVal === "off") {
        thinkingHint.textContent = offNative ? "Thinking: Off · 0 think tok" : "Thinking: On";
      } else {
        thinkingHint.textContent = `Thinking: On (${effortVal})`;
      }
    }
    const aecBadgeText = formatAecStatusBadge(snap, {
      greetingMode: state.voiceGreetingMode || DEFAULT_VOICE_GREETING_MODE,
    });
    if ($("voice-aec-badge")) $("voice-aec-badge").textContent = aecBadgeText;
    if (aecBadgeText !== lastAecBadgeText) {
      lastAecBadgeText = aecBadgeText;
      onAecStatusChanged?.(aecBadgeText, snap);
    }
    if ($("voice-guard-meta")) {
      $("voice-guard-meta").textContent = `${state.echoMode} · ${state.micFramesSent} fr`;
    }
    renderVoiceLiveFeed();
    renderVoiceXrayStrip();
    onDiagnosticsChanged?.();
  }

  function maybeSendOpeningGreeting() {
    if (!state.voiceModeActive || state.voiceGreetingSent || !state.micActive) return false;
    if (!state.audioWs || state.audioWs.readyState !== 1) return false;
    const ready = state.voiceSessionReady;
    const mouthReady = Boolean(ready?.mouth_ready || state.topology?.audio_out?.live);
    if (!ready || !mouthReady) return false;
    const mode = state.voiceGreetingMode || DEFAULT_VOICE_GREETING_MODE;
    if (mode === "off") return false;
    state.voiceGreetingSent = true;
    // A greeting typed in Settings wins. Otherwise the character picks one of his own.
    const typed = String(state.voiceGreetingText || "").trim();
    const text = typed && typed !== DEFAULT_VOICE_GREETING_TEXT ? typed : pickGreeting(avatarHost?.current() || "orb");
    ensureAudioReceiver().getAec()?.setCalibrationGreetingActive(true);
    try {
      state.audioWs.send(JSON.stringify({ type: "voice_greeting", mode, text }));
      renderVoiceStage();
      return true;
    } catch {
      state.voiceGreetingSent = false;
      ensureAudioReceiver().getAec()?.setCalibrationGreetingActive(false);
      return false;
    }
  }

  function sendManualVoiceTurn() {
    unlockSpeaker();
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
        // fall through to HTTP
      }
    }
    try {
      const res = await api.testChimeraMouth(text);
      if (res?.ok && res.pcm16_b64) {
        rx.playBase64Pcm16(res.pcm16_b64, res.sample_rate || 24000);
        state.voiceCaption = res.spoken_text || text;
        showToast("Playing voice output test…");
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

  async function triggerBargeIn(reason = "studio_v2_barge_in") {
    const frame = ensureAudioReceiver().buildBargeIn(reason);
    if (state.audioWs && state.audioWs.readyState === 1) state.audioWs.send(JSON.stringify(frame));
    try {
      await api.bargeInChimera(reason);
    } catch {
      // non-fatal
    }
    renderVoiceStage();
  }

  async function startVoiceSession() {
    const rx = ensureAudioReceiver();
    state.voiceModeActive = true;
    state.micMuted = false;
    state.voiceStatus = null;
    state.testingMouth = false;
    state.speechDetected = false;
    state.voiceGreetingSent = false;
    const initView = resolveVoiceOrbPresentation({
      capabilities: state.capabilities,
      chimeraStatus: state.chimeraStatus,
      voiceSessionReady: state.voiceSessionReady,
      topology: state.topology,
      echoMode: state.echoMode,
    });
    state.voiceOrbState = initView.isDirectAudioLive ? "listening" : "check";
    state.voiceCaption = initView.isDirectAudioLive
      ? "Speak naturally — Direct Neural Audio and AEC3 active."
      : TIER0_CHECK_SUBTITLE;

    $("chat-stage")?.classList.add("is-hidden");
    $("voice-stage")?.classList.remove("is-hidden");
    $("voice-stage")?.setAttribute("aria-hidden", "false");
    showAvatar();
    $("mode-btn-chat")?.classList.remove("is-active");
    $("mode-btn-voice")?.classList.add("is-active");
    renderVoiceStage();

    if (!state.topology) {
      api
        .getPipelineTopology()
        .then((topo) => {
          if (topo) {
            state.topology = topo;
            if (topo.voice_reasoning_effort) state.voiceReasoningEffort = topo.voice_reasoning_effort;
            renderVoiceStage();
          }
        })
        .catch(() => {});
    }

    if (!state.audioWs || state.audioWs.readyState > 1) {
      state.audioWsStatus = "connecting";
      state.audioWs = connectDirectAudioWs({
        cockpitClient,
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
          if (t === "tool_event" && msg.status === "completed" && msg.tool_name?.startsWith("cockpit.")) {
            onCockpitEvent?.(msg);
          } else if (t === "session_ready") {
            state.recordTakes = msg.record_takes === true;
            startTakes().catch(() => {});
            state.voiceSessionReady = msg;
            if (!state.chimeraStatus) state.chimeraStatus = {};
            if (msg.per_organ_modes) state.chimeraStatus.per_organ_modes = msg.per_organ_modes;
            if (typeof msg.live_neural_verified === "boolean") state.chimeraStatus.live_neural_verified = msg.live_neural_verified;
            if (msg.provider_receipt) state.chimeraStatus.provider_receipt = msg.provider_receipt;
            const liveNow = Boolean(msg.direct_audio_brain_ready || msg.live_neural_verified);
            state.voiceOrbState = state.micMuted ? "muted" : liveNow ? "listening" : "check";
            if (shouldShowNeuralXray(state) && state.audioWs && state.audioWs.readyState === 1) {
              try {
                state.audioWs.send(JSON.stringify({ type: "config", include_xray: true }));
              } catch {
                // ignore
              }
            }
            maybeSendOpeningGreeting();
          } else if (t === "ear_xray") {
            state.lastEarXray = msg;
            renderVoiceXrayStrip();
            onDiagnosticsChanged?.();
          } else if (t === "voice_greeting_ack") {
            if (!msg.skipped && msg.text) state.voiceCaption = String(msg.text);
            state.voiceLiveStreaming = false;
            state.voiceOrbState = state.micMuted ? "muted" : "listening";
          } else if (t === "voice_status") {
            state.voiceStatus = msg;
            state.testingMouth = false;
            state.voiceLiveStreaming = false;
            if (msg.message) state.voiceCaption = String(msg.message);
            if (msg.ready === false || msg.code === "DIRECT_AUDIO_BRAIN_OFFLINE") {
              state.voiceOrbState = state.micMuted ? "muted" : "check";
            } else {
              state.voiceOrbState = state.micMuted ? "muted" : "listening";
            }
          } else if (t === "thinking") {
            state.voiceOrbState = "thinking";
            state.voiceCaption = "Thinking…";
            state.voiceLiveTurnId = msg.turn_id ?? null;
            state.voiceLiveThinking = "";
            state.voiceLiveText = "";
            state.voiceLiveStreaming = true;
            state.voiceLiveThinkingOpen = true;
            state.voiceLiveThinkingUserToggled = false;
          } else if (t === "brain_thinking_delta") {
            state.voiceOrbState = "thinking";
            state.voiceLiveStreaming = true;
            if (!state.voiceLiveThinkingUserToggled) state.voiceLiveThinkingOpen = true;
            if (typeof msg.full_thinking === "string") {
              state.voiceLiveThinking = msg.full_thinking;
            } else if (msg.delta) {
              state.voiceLiveThinking = `${state.voiceLiveThinking || ""}${msg.delta}`;
            }
            if (!state.voiceLiveText) state.voiceCaption = "Thinking…";
          } else if (t === "brain_text_delta") {
            state.voiceLiveStreaming = true;
            if (typeof msg.full_text === "string") {
              state.voiceLiveText = msg.full_text;
            } else if (msg.delta) {
              state.voiceLiveText = `${state.voiceLiveText || ""}${msg.delta}`;
            }
            const preview = String(state.voiceLiveText || "").trim();
            if (preview) state.voiceCaption = preview;
          } else if (t === "brain_reply") {
            const think = String(msg.think || "").trim();
            const spoken = String(msg.say || msg.text || "").trim();
            if (think && !state.voiceLiveThinking) state.voiceLiveThinking = think;
            if (think && !state.voiceLiveThinkingUserToggled) state.voiceLiveThinkingOpen = true;
            if (spoken) {
              state.voiceLiveText = spoken;
              state.voiceCaption = spoken;
            }
          } else if (t === "ptt_ack") {
            if (msg.active === false && msg.committed === false) {
              state.voiceLiveStreaming = false;
              state.voiceOrbState = state.micMuted ? "muted" : "listening";
              state.voiceCaption = "Hold Space or Orb to speak.";
            }
          } else if (t === "voice_turn_silent") {
            state.voiceLiveStreaming = false;
            state.voiceOrbState = state.micMuted ? "muted" : "listening";
            const think = String(msg.think || "").trim();
            if (think) state.voiceLiveThinking = think;
            state.voiceLiveText = "";
            state.voiceCaption = "Ignored ambient noise · Listening";
          } else if (t === "turn_complete") {
            state.voiceLiveStreaming = false;
            state.voiceOrbState = state.micMuted ? "muted" : "listening";
            if (Array.isArray(msg.xray_tokens)) {
              state.lastEarXray = {
                turn_id: msg.turn_id,
                ear_version: msg.ear_version,
                num_tokens: msg.audio_num_tokens,
                hidden_size: msg.audio_hidden_size,
                xray_tokens: msg.xray_tokens,
                xray_meta: msg.xray_meta || {},
              };
            }
            const think = String(msg.think || "").trim();
            const spoken = String(msg.say || msg.text || "").trim();
            if (think) {
              state.voiceLiveThinking = think;
              if (!state.voiceLiveThinkingUserToggled) state.voiceLiveThinkingOpen = true;
            }
            if (spoken) {
              state.voiceLiveText = spoken;
              state.voiceCaption = spoken;
            } else if (!state.voiceLiveText) {
              state.voiceCaption = "Listening — speak naturally.";
            }
            onAppendVoiceTurn?.(msg);
          } else if (t === "barge_in_flush") {
            state.voiceLiveStreaming = false;
            state.voiceOrbState = state.micMuted ? "muted" : "listening";
          } else if (t === "test_mouth_ack") {
            state.testingMouth = false;
            if (msg.text) state.voiceCaption = String(msg.text);
          } else if (t === "error") {
            state.testingMouth = false;
            state.voiceLiveStreaming = false;
            state.voiceOrbState = state.micMuted ? "muted" : "listening";
            state.voiceCaption = String(msg.error || "Voice session error");
            showToast(state.voiceCaption, true);
          }
          renderVoiceStage();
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
          const nowMs = Date.now();
          const rxInst = ensureAudioReceiver();
          const spk = rxInst.getSpeakerState(nowMs);
          const aecOut = meta.pcmFloat32 ? rxInst.processMicFrame(meta.pcmFloat32) : null;
          let txBytes = frameBytes;

          if (state.echoMode === "full_duplex_aec") {
            // True full-duplex adaptive reference NLMS AEC: always send echo-cancelled residual e[n]
            if (aecOut?.residual?.length) {
              txBytes = float32ToPcm16Bytes(aecOut.residual);
            }
            const speakerGuardActive = Boolean(spk.speakerActive || spk.inEchoTail || aecOut?.farEndActive);
            // ONLY trigger client-side barge-in on true uncorrelated near-end double-talk!
            if (
              speakerGuardActive &&
              aecOut?.doubleTalk === true &&
              nowMs - state.lastAutoBargeInMs > 350
            ) {
              state.lastAutoBargeInMs = nowMs;
              triggerBargeIn("studio_v2_adaptive_aec_double_talk").catch(() => {});
            }
            if (nowMs - lastAecUiSyncMs >= 200) {
              lastAecUiSyncMs = nowMs;
              const snap = rxInst.getSnapshot();
              const badge = formatAecStatusBadge(snap, {
                greetingMode: state.voiceGreetingMode || DEFAULT_VOICE_GREETING_MODE,
              });
              if ($("voice-aec-badge")) $("voice-aec-badge").textContent = badge;
              if (badge !== lastAecBadgeText) {
                lastAecBadgeText = badge;
                onAecStatusChanged?.(badge, snap);
              }
            }
          } else {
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
          }

          state.micFramesSent += 1;
          if (state.audioWs && state.audioWs.readyState === 1) {
            try {
              state.audioWs.send(txBytes.buffer);
            } catch {
              // handled on ws close
            }
          }
        },
        onLevel: updateMicMeterUi,
        onError() {},
      });
    }

    try {
      await state.micStreamer.start();
      state.micActive = true;
      state.micPermissionDenied = false;
      if (state.voiceCaption?.includes("permission denied")) {
        state.voiceCaption = "";
      }
      maybeSendOpeningGreeting();
    } catch {
      state.micActive = false;
      state.micPermissionDenied = true;
      state.voiceCaption = "Microphone unavailable or permission denied — grant mic access to stream live.";
    }
    renderVoiceStage();
  }

  function exitVoiceMode() {
    state.voiceModeActive = false;
    state.micActive = false;
    state.micPermissionDenied = false;
    state.micMuted = false;
    state.pttPressed = false;
    state.voiceGreetingSent = false;
    state.micStreamer?.stop();
    state.audioReceiver?.getAec()?.setCalibrationGreetingActive(false);
    state.audioReceiver?.flushSpeakerOutput();
    if (state.audioWs) {
      try {
        state.audioWs.close();
      } catch {
        // ignore
      }
      state.audioWs = null;
      state.audioWsStatus = "disconnected";
    }
    state.micPeakNorm = 0;
    updateMicMeterUi(0, linearRmsToDbfs(0, DBFS_FLOOR));
    $("voice-settings-popover")?.classList.add("is-hidden");
    $("voice-stage")?.classList.add("is-hidden");
    $("voice-stage")?.setAttribute("aria-hidden", "true");
    avatarHost?.stop();
    $("chat-stage")?.classList.remove("is-hidden");
    $("mode-btn-chat")?.classList.add("is-active");
    $("mode-btn-voice")?.classList.remove("is-active");
    onDiagnosticsChanged?.();
  }

  let pttReleaseTimer = null;

  function setPttPressed(pressed) {
    const next = Boolean(pressed);
    if (state.pttPressed === next) return;
    if (pttReleaseTimer) {
      clearTimeout(pttReleaseTimer);
      pttReleaseTimer = null;
    }
    state.pttPressed = next;
    if (next && state.voiceModeActive && state.echoMode === "push_to_talk") {
      unlockSpeaker();
      state.speechDetected = true;
      state.voiceOrbState = "listening";
      state.voiceCaption = "Recording… release Space or button to send.";
      const spk = ensureAudioReceiver().getSpeakerState();
      if (spk.speakerActive || spk.inEchoTail) triggerBargeIn("studio_v2_ptt_barge_in").catch(() => {});
      if (state.audioWs && state.audioWs.readyState === 1) {
        try {
          state.audioWs.send(JSON.stringify({ type: "ptt_start" }));
        } catch {
          // ignore
        }
      }
    } else if (!next && state.voiceModeActive && state.echoMode === "push_to_talk") {
      state.speechDetected = false;
      state.voiceOrbState = "thinking";
      state.voiceCaption = "Sending turn…";
      // Wait 80 ms so the final browser audio chunk flushes over WS before committing!
      pttReleaseTimer = setTimeout(() => {
        pttReleaseTimer = null;
        if (state.audioWs && state.audioWs.readyState === 1) {
          try {
            state.audioWs.send(JSON.stringify({ type: "ptt_end" }));
          } catch {
            // ignore
          }
        }
      }, 80);
    }
    renderVoiceStage();
  }

  function wire() {
    $("btn-voice-mute")?.addEventListener("click", () => {
      state.micMuted = !state.micMuted;
      if (state.micMuted) updateMicMeterUi(0, linearRmsToDbfs(0, DBFS_FLOOR));
      renderVoiceStage();
    });
    $("btn-voice-transcript-toggle")?.addEventListener("click", () => {
      const next = setShowVoiceTranscript(!(state.showVoiceTranscript !== false));
      state.showVoiceTranscript = next;
      renderVoiceLiveFeed();
      onShowVoiceTranscriptChanged?.(next);
      showToast(`Live voice text & thinking ${next ? "ON" : "OFF"}`);
    });
    $("voice-think-disclosure")?.addEventListener("toggle", (evt) => {
      const el = evt.currentTarget;
      if (el?.dataset?.programmaticToggle === "1") return;
      state.voiceLiveThinkingUserToggled = true;
      state.voiceLiveThinkingOpen = Boolean(el?.open);
    });
    $("btn-voice-settings")?.addEventListener("click", (e) => {
      e.stopPropagation();
      const closed = $("voice-settings-popover")?.classList.toggle("is-hidden");
      $("btn-voice-settings")?.setAttribute("aria-expanded", String(!closed));
    });
    $("btn-voice-end")?.addEventListener("click", () => exitVoiceMode());
    $("audio-echo-mode")?.addEventListener("change", (evt) => {
      state.echoMode = evt.target.value || "full_duplex_aec";
      state.pttPressed = false;
      renderVoiceStage();
    });
    $("audio-thinking-mode")?.addEventListener("change", async (evt) => {
      const val = String(evt.target.value || "low").toLowerCase();
      state.voiceReasoningEffort = val;
      try {
        const res = await api.selectChimeraPipeline({ voice_reasoning_effort: val });
        if (res?.topology) {
          state.topology = res.topology;
          if (res.topology.voice_reasoning_effort) {
            state.voiceReasoningEffort = res.topology.voice_reasoning_effort;
          }
        }
        const offNative = state.topology?.brain?.active?.thinking_off_supported !== false;
        const msg =
          val === "off"
            ? offNative
              ? "Thinking: Off (Instant Voice)"
              : "Thinking: Off requested"
            : `Voice thinking → ${val}`;
        showToast(msg);
      } catch (err) {
        showToast(`Failed to update thinking mode: ${err.message}`, true);
      }
      renderVoiceStage();
    });

    $("audio-packet-mode")?.addEventListener("change", async (evt) => {
      const val = String(evt.target.value || "clean_speech").toLowerCase();
      state.voicePacketMode = val;
      try {
        const res = await api.selectChimeraPipeline({ voice_packet_mode: val });
        if (res?.topology) state.topology = res.topology;
        showToast(
          val === "clean_speech"
            ? "Clean Speech ON (stripping 8 unaligned v5 prefix tokens)"
            : "Full Packet ON (+ 8 prosody/JELAR tokens)",
        );
      } catch (err) {
        showToast(`Failed to switch audio packet mode: ${err.message}`, true);
      }
      renderVoiceStage();
    });

    const pttBtn = $("btn-voice-ptt");
    pttBtn?.addEventListener("pointerdown", (evt) => {
      evt.preventDefault();
      try { pttBtn.setPointerCapture?.(evt.pointerId); } catch {}
      unlockSpeaker();
      setPttPressed(true);
    });
    pttBtn?.addEventListener("pointerup", () => setPttPressed(false));
    pttBtn?.addEventListener("pointercancel", () => setPttPressed(false));

    const voiceOrb = $("voice-orb");
    voiceOrb?.addEventListener("pointerdown", (evt) => {
      if (!state.voiceModeActive || state.echoMode !== "push_to_talk") return;
      evt.preventDefault();
      try { voiceOrb.setPointerCapture?.(evt.pointerId); } catch {}
      unlockSpeaker();
      setPttPressed(true);
    });
    voiceOrb?.addEventListener("pointerup", () => {
      if (state.echoMode === "push_to_talk") setPttPressed(false);
    });
    voiceOrb?.addEventListener("pointercancel", () => {
      if (state.echoMode === "push_to_talk") setPttPressed(false);
    });

    $("btn-voice-ptt-toggle")?.addEventListener("click", () => {
      const nextMode = state.echoMode === "push_to_talk" ? "full_duplex_aec" : "push_to_talk";
      state.echoMode = nextMode;
      state.pttPressed = false;
      if ($("audio-echo-mode")) $("audio-echo-mode").value = nextMode;
      showToast(nextMode === "push_to_talk" ? "Push-to-Talk ON (Hold Space or Orb)" : "Hands-Free Auto Mic ON");
      renderVoiceStage();
    });
    $("btn-voice-send-turn")?.addEventListener("click", () => sendManualVoiceTurn());
    $("btn-voice-test-mouth")?.addEventListener("click", () => runTestMouthOutput().catch(() => {}));

    window.addEventListener("keydown", (evt) => {
      if (evt.code !== "Space" || evt.repeat) return;
      if (!state.voiceModeActive || state.echoMode !== "push_to_talk") return;
      const tag = (document.activeElement?.tagName || "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || document.activeElement?.isContentEditable) return;
      evt.preventDefault();
      setPttPressed(true);
    });
    window.addEventListener("keyup", (evt) => {
      if (evt.code !== "Space" || !state.voiceModeActive || state.echoMode !== "push_to_talk") return;
      setPttPressed(false);
    });
  }

  return {
    unlockSpeaker,
    startVoiceSession,
    exitVoiceMode,
    renderVoiceStage,
    renderVoiceXrayStrip,
    syncXrayPreference,
    runTestMouthOutput,
    triggerBargeIn,
    wire,
  };
}

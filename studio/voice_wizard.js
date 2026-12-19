/**
 * Wave 2 — Hardware Quick-Setup Wizard & Blind-Friendly Local Voice Stack
 *
 * Strictly enforces:
 *   - Hardware Quick-Setup Wizard: CPU-only hardware & loopback port probe,
 *     live adapter hot-swap enforcing the hard >= 65,536 (64k) thinking-model
 *     output floor, and strictly human-press-only verified HF install proposals
 *     (SNAP-R301 — never auto-downloads weights).
 *   - Blind-Friendly Local Voice Stack (comfyui-snap Addendum I §5 trust boundaries):
 *     1. Microphone is strictly OFF by default (never auto-captures audio).
 *     2. Half-Duplex Push-to-Talk writes to the visible, editable `#chat-input`
 *        draft box — NEVER auto-sends without explicit human confirmation.
 *     3. Voice is NEVER authentication, confirmation, or authority (cannot approve
 *        guardrails, reconfigure backends, or execute privileged writes).
 *     4. Honest `SpeechProvider` capability declarations (`offline: true|'unknown'`,
 *        `rawAudioDestination: 'local'|'unknown'`, zero silent cloud fallback).
 *     5. One canonical semantic packet drives ARIA live announcements, Screen-Reader
 *        Pass-Through (`Alt+Shift+S`), optional TTS with smart `<think>` filtering,
 *        Web Audio `sfx_synth` earcons, and `Alt+D` "Describe Current View" narration.
 */

const VOICE_PREFS_KEY = "kvlink-studio-voice";
const MIN_THINKING_MAX_TOKENS = 65536;

export const DEFAULT_VOICE_PREFS = Object.freeze({
  providerId: "sr_passthrough",
  srPassThrough: true,
  ttsEnabled: false,
  ttsRate: 1.05,
  earconsEnabled: true,
  readThinkingSummary: false,
  pttShortcutEnabled: true,
});

function hasBrowserSTT() {
  return typeof window !== "undefined" && Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
}

function hasBrowserTTS() {
  return typeof window !== "undefined" && typeof window.speechSynthesis !== "undefined";
}

/** Honest SpeechProvider capability table — never fakes offline guarantees. */
export function getSpeechProviders() {
  return [
    {
      id: "sr_passthrough",
      tier: "Tier 0",
      label: "Screen-Reader Pass-Through (Orca / NVDA / JAWS ARIA Live)",
      offline: true,
      rawAudioDestination: "local",
      sttSupported: false,
      ttsSupported: true,
      silentCloudFallback: false,
      note: "Recommended for screen-reader users: mutes browser speech so Studio never talks over Orca/NVDA/JAWS.",
    },
    {
      id: "browser_webspeech",
      tier: "Tier 0 (Accessibility Dictation Only)",
      label: "Accessibility Text Dictation (Browser Speech API — Non-Chimera)",
      offline: "unknown",
      rawAudioDestination: "unknown",
      sttSupported: hasBrowserSTT(),
      ttsSupported: hasBrowserTTS(),
      silentCloudFallback: false,
      note: "Accessibility text-drafting helper only (isolated from Chimera Direct Neural Audio). Browser SpeechRecognition may route audio to your browser vendor — disclosed honestly.",
    },
    {
      id: "platoear_direct_neural_audio",
      tier: "Tier 1 (Chimera Direct Neural Audio)",
      label: "Chimera PlatoEar Direct Neural Audio (20 ms WS · /ws/studio/chimera/direct_audio)",
      offline: true,
      rawAudioDestination: "local",
      sttSupported: false,
      ttsSupported: true,
      silentCloudFallback: false,
      note: "100% local Direct Neural Audio via PlatoEar + Duplex-JEPA + Dual-Mouth over /ws/studio/chimera/direct_audio. Open the Chimera Voice cockpit to stream live 20 ms PCM16 frames.",
    },
  ];
}

export function loadVoicePrefs() {
  try {
    const raw = localStorage.getItem(VOICE_PREFS_KEY);
    if (!raw) return { ...DEFAULT_VOICE_PREFS };
    const parsed = JSON.parse(raw);
    return { ...DEFAULT_VOICE_PREFS, ...(parsed && typeof parsed === "object" ? parsed : {}) };
  } catch {
    return { ...DEFAULT_VOICE_PREFS };
  }
}

export function saveVoicePrefs(next) {
  const merged = { ...DEFAULT_VOICE_PREFS, ...(next || {}) };
  try {
    localStorage.setItem(VOICE_PREFS_KEY, JSON.stringify(merged));
  } catch {
    // ignore storage quota / private mode
  }
  return merged;
}

/**
 * Strip raw `<think>...</think>` reasoning traces before speaking so blind users
 * never get drowned in 20,000+ internal chain-of-thought tokens.
 */
export function stripThinkBlocksForSpeech(rawText, { thinkTokens = 0, readThinkingSummary = false } = {}) {
  const src = String(rawText || "");
  const thinkMatches = src.match(/<think>[\s\S]*?<\/think>/gi) || [];
  let cleaned = src
    .replace(/<think>[\s\S]*?<\/think>/gi, " ")
    .replace(/<think>[\s\S]*$/gi, " ")
    .replace(/```[\s\S]*?```/g, " Code block omitted from speech. ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[#*_>]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  if (cleaned.length > 900) {
    cleaned = cleaned.slice(0, 900).trimEnd() + "…";
  }

  const parts = [];
  if (readThinkingSummary && (thinkTokens > 0 || thinkMatches.length > 0)) {
    const tokLabel = thinkTokens > 0 ? `${thinkTokens} reasoning tokens` : `${thinkMatches.length} reasoning block`;
    parts.push(`Reasoning finished (${tokLabel}).`);
  }
  if (cleaned) parts.push(cleaned);
  return parts.join(" ").trim();
}

/**
 * Procedural Web Audio `sfx_synth` earcons (zero external network/audio files).
 */
export function createEarconSynth() {
  let audioCtx = null;
  let lastPlayed = null;

  function isReducedMotion() {
    if (document.documentElement.dataset.a11yMotion === "reduce") return true;
    try {
      return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch {
      return false;
    }
  }

  function play(kind, { enabled = true } = {}) {
    if (!enabled) return false;
    lastPlayed = { kind, ts: Date.now(), reducedMotion: isReducedMotion() };
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return true;
    try {
      if (!audioCtx) audioCtx = new AudioCtx();
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      const now = audioCtx.currentTime;
      const patterns = {
        mic_start: [[440, 0.0, 0.07], [659.25, 0.07, 0.09]],
        mic_stop: [[587.33, 0.0, 0.07], [392.0, 0.07, 0.09]],
        mount_ok: [[523.25, 0.0, 0.06], [783.99, 0.06, 0.08]],
        stream_done: [[523.25, 0.0, 0.06], [659.25, 0.06, 0.06], [783.99, 0.12, 0.1]],
        think_pulse: [[392.0, 0.0, 0.04]],
        error: [[220.0, 0.0, 0.09], [185.0, 0.11, 0.12]],
        view_describe: [[493.88, 0.0, 0.06], [587.33, 0.06, 0.07]],
      };
      const notes = patterns[kind] || [[440, 0.0, 0.06]];
      const peakGain = isReducedMotion() ? 0.04 : 0.09;
      for (const [freq, offset, dur] of notes) {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = kind === "error" ? "triangle" : "sine";
        osc.frequency.setValueAtTime(freq, now + offset);
        gain.gain.setValueAtTime(0.0001, now + offset);
        gain.gain.exponentialRampToValueAtTime(peakGain, now + offset + 0.012);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + dur);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now + offset);
        osc.stop(now + offset + dur + 0.015);
      }
      return true;
    } catch {
      return false;
    }
  }

  return {
    play,
    getLastPlayed: () => lastPlayed,
  };
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Initialize Wave 2: Hardware Quick-Setup Wizard + Blind-Friendly Local Voice Stack.
 */
export function initVoiceAndWizard({
  sdk,
  announceLive,
  showBreadcrumb,
  syncOverlayInert,
  trapFocusInModal,
  getState,
  refreshShell,
}) {
  const $ = (sel) => document.querySelector(sel);
  let voicePrefs = loadVoicePrefs();
  const earcons = createEarconSynth();
  const packetHistory = [];
  let pttActive = false;
  let recognition = null;
  let wizardPrevFocus = null;
  let wizardBannerDismissed = false;
  let lastProbeData = null;

  // -------------------------------------------------------------------------
  // 1. Canonical Semantic Packet Router (UI + ARIA Live + TTS + Earcons)
  // -------------------------------------------------------------------------
  function speakText(text) {
    if (!text || voicePrefs.srPassThrough || !voicePrefs.ttsEnabled) return false;
    if (voicePrefs.providerId !== "browser_webspeech" || !hasBrowserTTS()) return false;
    try {
      window.speechSynthesis.cancel();
      const utt = new SpeechSynthesisUtterance(text);
      utt.rate = Math.min(2.0, Math.max(0.6, Number(voicePrefs.ttsRate || 1.05)));
      window.speechSynthesis.speak(utt);
      return true;
    } catch {
      return false;
    }
  }

  function stopSpeaking() {
    if (hasBrowserTTS()) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // ignore
      }
    }
  }

  function emitSemanticPacket({
    kind = "status",
    summary = "",
    detail = "",
    spoken = "",
    priority = "polite",
    earcon = null,
  } = {}) {
    const packet = {
      id: `pkt_${Date.now()}_${packetHistory.length + 1}`,
      ts: new Date().toISOString(),
      kind,
      summary: String(summary || "").trim(),
      detail: String(detail || "").trim(),
      spoken: String(spoken || summary || "").trim(),
      priority: priority === "assertive" ? "assertive" : "polite",
      srPassThrough: Boolean(voicePrefs.srPassThrough),
      earcon: earcon || null,
    };
    packetHistory.unshift(packet);
    if (packetHistory.length > 30) packetHistory.length = 30;

    if (packet.summary) {
      announceLive(packet.summary, { priority: packet.priority, verboseOnly: false });
    }
    if (earcon) {
      earcons.play(earcon, { enabled: voicePrefs.earconsEnabled });
    }
    if (packet.spoken && !voicePrefs.srPassThrough && voicePrefs.ttsEnabled) {
      speakText(packet.spoken);
    }
    renderVoiceStatusUI();
    return packet;
  }

  // -------------------------------------------------------------------------
  // 2. Alt+D "Describe Current View" Blind-Friendly Narrator
  // -------------------------------------------------------------------------
  function describeCurrentView() {
    const st = (typeof getState === "function" ? getState() : null) || {};
    const theme = document.documentElement.dataset.theme || "sage-light";
    const skin = st.skinId || $("#skin-select")?.value || "code_ide";
    const adapterLive = Boolean(st.adapter?.live);
    const adapterName = st.adapter?.adapter || "backend";
    const modelId = st.adapter?.model_id || "no model";
    const bricks = Array.isArray(st.activeBricks) ? st.activeBricks : [];
    const hot = bricks.find((b) => b.tier === "T2");
    const totalTok = Number(st.busSlotRibbon?.total_tokens || st.lastMount?.total_tokens || 0);
    const activeRail = document.querySelector(".rail-tab.active")?.textContent?.trim() || "Files";
    const activeWbTab = document.querySelector("#skin-tabbar .wb-tab.active")?.textContent?.trim() || "Editor";
    const openFile = document.querySelector("#editor-filename, .editor-filename")?.textContent?.trim() || "no file open";

    const summary = [
      `KVDeck Studio view: theme ${theme}, skin ${skin}, workbench tab ${activeWbTab}, left rail ${activeRail}.`,
      adapterLive
        ? `Backend live on ${adapterName} (${modelId}).`
        : `Backend offline (${adapterName}) — press Backend status button to open Hardware Quick-Setup Wizard.`,
      bricks.length
        ? `${bricks.length} KV brick${bricks.length === 1 ? "" : "s"} mounted (${totalTok.toLocaleString()} tokens of 196k${hot ? `, Hot T2 on ${hot.title || hot.file}` : ""}).`
        : "Zero KV bricks mounted.",
      `Active editor: ${openFile}.`,
      `Voice mode: ${voicePrefs.srPassThrough ? "Screen-Reader Pass-Through active" : voicePrefs.providerId}, microphone ${pttActive ? "listening" : "off"}.`,
    ].join(" ");

    showBreadcrumb("Describe View announced (Alt+D)");
    return emitSemanticPacket({
      kind: "describe_view",
      summary,
      spoken: summary,
      priority: "polite",
      earcon: "view_describe",
    });
  }

  // -------------------------------------------------------------------------
  // 3. Alt+Shift+S Screen-Reader Pass-Through Toggle
  // -------------------------------------------------------------------------
  function toggleSrPassThrough(forceVal = null) {
    const nextVal = forceVal === null ? !voicePrefs.srPassThrough : Boolean(forceVal);
    voicePrefs = saveVoicePrefs({
      ...voicePrefs,
      srPassThrough: nextVal,
      providerId: nextVal ? "sr_passthrough" : voicePrefs.providerId === "sr_passthrough" ? "browser_webspeech" : voicePrefs.providerId,
    });
    if (nextVal) stopSpeaking();
    syncVoiceControlsUI();
    showBreadcrumb(nextVal ? "Screen-Reader Pass-Through ON (Alt+Shift+S)" : "Screen-Reader Pass-Through OFF");
    return emitSemanticPacket({
      kind: "sr_passthrough",
      summary: nextVal
        ? "Screen-Reader Pass-Through enabled. Browser speech muted so screen reader has priority."
        : "Screen-Reader Pass-Through disabled.",
      priority: "polite",
      earcon: "mount_ok",
    });
  }

  // -------------------------------------------------------------------------
  // 4. Half-Duplex Push-to-Talk V1 (Draft-Only, Mic OFF by Default)
  // -------------------------------------------------------------------------
  function stopPTT({ announce = true } = {}) {
    if (!pttActive && !recognition) return;
    pttActive = false;
    if (recognition) {
      try {
        recognition.onresult = null;
        recognition.onerror = null;
        recognition.onend = null;
        recognition.stop();
      } catch {
        // ignore
      }
      recognition = null;
    }
    renderVoiceStatusUI();
    if (announce) {
      emitSemanticPacket({
        kind: "ptt_stop",
        summary: "Microphone stopped. Review and edit your draft in the message box before pressing Send.",
        priority: "polite",
        earcon: "mic_stop",
      });
    }
  }

  function startPTT() {
    if (pttActive) {
      stopPTT();
      return;
    }
    // Half-duplex: stop any ongoing browser TTS before opening mic
    stopSpeaking();

    if (voicePrefs.providerId === "platoear_direct_neural_audio") {
      emitSemanticPacket({
        kind: "ptt_use_chimera_direct_audio",
        summary:
          "PlatoEar Direct Neural Audio runs in the Chimera Voice cockpit (/ws/studio/chimera/direct_audio) with zero speech-to-text stage.",
        priority: "polite",
        earcon: "mount_ok",
      });
      return;
    }

    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      emitSemanticPacket({
        kind: "ptt_unavailable",
        summary:
          "Browser SpeechRecognition is not available in this browser. Type in the composer or open Chimera Voice (PlatoEar Direct Neural Audio) for 100% local voice.",
        priority: "assertive",
        earcon: "error",
      });
      return;
    }

    try {
      const rec = new SpeechRec();
      rec.continuous = false;
      rec.interimResults = true;
      rec.lang = navigator.language || "en-US";
      const input = $("#chat-input");
      const baseDraft = input ? input.value.trim() : "";

      rec.onresult = (ev) => {
        let transcript = "";
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          transcript += ev.results[i][0]?.transcript || "";
        }
        transcript = transcript.trim();
        if (input && transcript) {
          // Strictly draft-only: never auto-sends, never grants confirmation authority
          input.value = baseDraft ? `${baseDraft} ${transcript}` : transcript;
          input.dataset.voiceDraftUntrusted = "true";
        }
      };

      rec.onerror = (ev) => {
        pttActive = false;
        recognition = null;
        renderVoiceStatusUI();
        emitSemanticPacket({
          kind: "ptt_error",
          summary: `Push-to-Talk error: ${ev.error || "microphone unavailable"}.`,
          priority: "assertive",
          earcon: "error",
        });
      };

      rec.onend = () => {
        if (pttActive) {
          stopPTT({ announce: true });
        }
      };

      recognition = rec;
      pttActive = true;
      rec.start();
      renderVoiceStatusUI();
      emitSemanticPacket({
        kind: "ptt_start",
        summary: "Push-to-Talk listening (half-duplex draft mode). Speak your message; review text before sending.",
        priority: "polite",
        earcon: "mic_start",
      });
    } catch (err) {
      pttActive = false;
      recognition = null;
      renderVoiceStatusUI();
      emitSemanticPacket({
        kind: "ptt_error",
        summary: `Could not start microphone: ${err?.message || err}`,
        priority: "assertive",
        earcon: "error",
      });
    }
  }

  function renderVoiceStatusUI() {
    const pttBtn = $("#btn-voice-ptt");
    if (pttBtn) {
      pttBtn.setAttribute("aria-pressed", pttActive ? "true" : "false");
      pttBtn.classList.toggle("is-recording", pttActive);
      pttBtn.title = pttActive
        ? "Stop Push-to-Talk microphone (Alt+V) — draft only, never auto-sends"
        : "Push-to-Talk voice draft (Alt+V) — mic OFF by default, editable before Send";
    }
    const srPill = $("#btn-voice-sr-mode");
    if (srPill) {
      srPill.setAttribute("aria-pressed", voicePrefs.srPassThrough ? "true" : "false");
      srPill.textContent = voicePrefs.srPassThrough ? "SR Pass" : voicePrefs.ttsEnabled ? "TTS On" : "Voice";
    }
    const logEl = $("#voice-packet-log");
    if (logEl) {
      if (!packetHistory.length) {
        logEl.innerHTML = `<div class="muted-label">No announcements yet. Press Alt+D to describe the current view.</div>`;
      } else {
        logEl.innerHTML = packetHistory
          .slice(0, 6)
          .map(
            (p) =>
              `<div class="voice-log-row"><span class="badge">${esc(p.kind)}</span> <span>${esc(p.summary)}</span></div>`
          )
          .join("");
      }
    }
  }

  function syncVoiceControlsUI() {
    const provSel = $("#voice-provider-select");
    const srChk = $("#voice-sr-passthrough-chk");
    const ttsChk = $("#voice-tts-enabled-chk");
    const earChk = $("#voice-earcons-chk");
    const thinkChk = $("#voice-think-summary-chk");
    const capEl = $("#voice-provider-caps");
    const providers = getSpeechProviders();

    if (provSel) provSel.value = voicePrefs.providerId;
    if (srChk) srChk.checked = Boolean(voicePrefs.srPassThrough);
    if (ttsChk) {
      ttsChk.checked = Boolean(voicePrefs.ttsEnabled);
      ttsChk.disabled = Boolean(voicePrefs.srPassThrough);
    }
    if (earChk) earChk.checked = Boolean(voicePrefs.earconsEnabled);
    if (thinkChk) thinkChk.checked = Boolean(voicePrefs.readThinkingSummary);

    if (capEl) {
      const cur = providers.find((p) => p.id === voicePrefs.providerId) || providers[0];
      capEl.innerHTML = `
        <div><strong>${esc(cur.tier)}:</strong> ${esc(cur.label)}</div>
        <div class="a11y-hint">offline: <code>${esc(String(cur.offline))}</code> · rawAudioDestination: <code>${esc(cur.rawAudioDestination)}</code> · silentCloudFallback: <code>false</code></div>
        <div class="a11y-hint">${esc(cur.note)}</div>
      `;
    }
    renderVoiceStatusUI();
  }

  // -------------------------------------------------------------------------
  // 5. Hardware Quick-Setup Wizard (Modal + Non-Blocking Offline Banner)
  // -------------------------------------------------------------------------
  function renderOfflineBanner(st) {
    const banner = $("#offline-setup-banner");
    if (!banner) return;
    const isOffline = Boolean(st && st.adapter && st.adapter.live === false);
    if (isOffline && !wizardBannerDismissed) {
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }
  }

  function renderSetupWizard(probe) {
    lastProbeData = probe;
    const body = $("#setup-wizard-probe-body");
    if (!body) return;

    if (!probe || !probe.ok) {
      body.innerHTML = `<div class="muted-label">Hardware probe unavailable. You can still configure an adapter manually below.</div>`;
      return;
    }

    const gpus = Array.isArray(probe.gpus) ? probe.gpus : [];
    const gpuText = gpus.length
      ? gpus.map((g) => `${g.name} (${g.vram_total_gib} GiB VRAM, ${g.vram_free_gib} GiB free)`).join(" · ")
      : probe.platform?.is_apple_unified
        ? `Apple Silicon Unified Memory (${probe.host_ram?.total_gib ?? "?"} GiB)`
        : "No dedicated GPU detected (CPU / remote loopback mode)";

    const ramText = probe.host_ram?.total_gib
      ? `${probe.host_ram.total_gib} GiB total${probe.host_ram.available_gib != null ? ` (${probe.host_ram.available_gib} GiB avail)` : ""}`
      : "Unknown";

    const ports = Array.isArray(probe.local_backends) ? probe.local_backends : [];
    const portsHtml = ports
      .map(
        (b) => `
          <div class="wizard-port-row ${b.live ? "is-live" : ""}">
            <div class="wizard-port-meta">
              <strong>${b.live ? "●" : "○"} ${esc(b.label)}</strong>
              <span class="muted-label"><code>${esc(b.base_url)}</code> · ${esc(b.adapter)} · ${b.live ? `LIVE (${b.latency_ms}ms)` : "offline"}</span>
            </div>
            <button
              type="button"
              class="btn btn-xs ${b.live ? "btn-accent" : ""}"
              data-wizard-connect-adapter="${esc(b.adapter)}"
              data-wizard-connect-url="${esc(b.base_url)}"
              data-wizard-connect-model="${esc((b.models && b.models[0]) || "")}"
            >${b.live ? "Connect Live" : "Use URL"}</button>
          </div>
        `
      )
      .join("");

    const rec = probe.recommended_tier || {};
    body.innerHTML = `
      <div class="wizard-hw-grid">
        <div class="wizard-hw-card">
          <div class="wizard-hw-label">Detected Compute</div>
          <div class="wizard-hw-val">${esc(gpuText)}</div>
          <div class="a11y-hint">Host RAM: ${esc(ramText)} · ${esc(probe.platform?.cpu_count || "?")} CPU threads · ${esc(probe.platform?.system || "")}</div>
        </div>
        <div class="wizard-hw-card">
          <div class="wizard-hw-label">Recommended Apache-2.0 Tier</div>
          <div class="wizard-hw-val">${esc(rec.title || "Local Model")}</div>
          <div class="a11y-hint"><code>${esc(rec.model_repo || "")}</code> (${esc(rec.quant_format || "")}) · ctx ${esc(rec.recommended_ctx || 65536)} · <strong>≥ ${MIN_THINKING_MAX_TOKENS.toLocaleString()} output token floor</strong></div>
          <div style="margin-top:6px; display:flex; gap:6px; flex-wrap:wrap;">
            <button type="button" id="btn-wizard-proposal" class="btn btn-xs" data-tier-id="${esc(rec.tier_id || "cpu_compact")}">Generate Human-Only Install Proposal (SNAP-R301)</button>
          </div>
          <div id="wizard-proposal-output" class="wizard-proposal-box hidden" aria-live="polite"></div>
        </div>
      </div>
      <div class="wizard-section-hdr">Local Loopback Engines (127.0.0.1) — ${esc(probe.live_backend_count || 0)} Live</div>
      <div class="wizard-ports-list">${portsHtml || '<div class="muted-label">No local ports probed.</div>'}</div>
    `;

    // Wire 1-click port connect buttons
    body.querySelectorAll("[data-wizard-connect-url]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const adapterType = btn.getAttribute("data-wizard-connect-adapter") || "helios";
        const baseUrl = btn.getAttribute("data-wizard-connect-url") || "http://127.0.0.1:8010";
        const model = btn.getAttribute("data-wizard-connect-model") || "";
        const selA = $("#wizard-adapter-select");
        const inpU = $("#wizard-url-input");
        const inpM = $("#wizard-model-input");
        if (selA) selA.value = adapterType;
        if (inpU) inpU.value = baseUrl;
        if (inpM && model) inpM.value = model;
        await applyWizardAdapter(btn);
      });
    });

    // Wire SNAP-R301 human-press-only proposal generator (never auto-downloads!)
    $("#btn-wizard-proposal")?.addEventListener("click", async (ev) => {
      const tierId = ev.currentTarget.getAttribute("data-tier-id") || "cpu_compact";
      const outEl = $("#wizard-proposal-output");
      if (!outEl) return;
      outEl.classList.remove("hidden");
      outEl.textContent = "Generating verified SHA-256 install proposal…";
      try {
        const prop = await sdk.hardware.installProposal({ tierId });
        outEl.innerHTML = `
          <div><strong>Proposal Only (Zero Auto-Download):</strong> <code>${esc(prop.repo_id)}</code> / <code>${esc(prop.filename)}</code> (${esc(prop.license)})</div>
          <div class="a11y-hint">Target: <code>${esc(prop.target_path)}</code> · min_output_tokens: <code>${esc(prop.min_output_tokens)}</code></div>
          <pre tabindex="0"><code>${esc(prop.recommended_cli)}</code></pre>
        `;
        announceLive(`Generated human-only install proposal for ${prop.repo_id}. Nothing was downloaded automatically.`);
      } catch (err) {
        outEl.textContent = `Proposal error: ${err.message}`;
      }
    });

    // Seed manual inputs from current adapter
    const cur = probe.current_adapter || {};
    const selA = $("#wizard-adapter-select");
    const inpU = $("#wizard-url-input");
    const inpM = $("#wizard-model-input");
    const inpMax = $("#wizard-maxtokens-input");
    if (selA && cur.name) {
      selA.value = cur.name === "openai_fallback" ? "openai" : cur.name;
    }
    if (inpU && cur.base_url && !inpU.value) inpU.value = cur.base_url;
    if (inpM && cur.default_model && !inpM.value) inpM.value = cur.default_model;
    if (inpMax) inpMax.value = String(Math.max(MIN_THINKING_MAX_TOKENS, Number(cur.configured_max_tokens || MIN_THINKING_MAX_TOKENS)));
  }

  let wizardAutoCloseTimer = null;

  async function applyWizardAdapter(triggerBtn = null) {
    if (wizardAutoCloseTimer) {
      clearTimeout(wizardAutoCloseTimer);
      wizardAutoCloseTimer = null;
    }
    const statusEl = $("#wizard-status-msg");
    const submitBtn = $("#setup-wizard-form button[type='submit']");
    const activeBtn = triggerBtn || submitBtn;
    const origLabel = activeBtn ? activeBtn.textContent : "";
    const adapterType = $("#wizard-adapter-select")?.value || "helios";
    const baseUrl = ($("#wizard-url-input")?.value || "").trim();
    const defaultModel = ($("#wizard-model-input")?.value || "").trim() || null;
    const reqMax = Number($("#wizard-maxtokens-input")?.value || MIN_THINKING_MAX_TOKENS);
    const maxTokens = Math.max(MIN_THINKING_MAX_TOKENS, Number.isFinite(reqMax) ? reqMax : MIN_THINKING_MAX_TOKENS);
    if ($("#wizard-maxtokens-input")) $("#wizard-maxtokens-input").value = String(maxTokens);

    if (!baseUrl) {
      if (statusEl) statusEl.textContent = "Please enter a valid http:// or https:// backend URL.";
      return;
    }
    if (activeBtn) {
      activeBtn.disabled = true;
      activeBtn.textContent = "Connecting…";
    }
    if (statusEl) statusEl.textContent = `Connecting ${adapterType} at ${baseUrl} (64k floor: ${maxTokens})…`;
    try {
      const res = await sdk.hardware.reconfigureAdapter({
        adapterType,
        baseUrl,
        defaultModel,
        maxTokens,
      });
      const live = Boolean(res.health?.live);
      if (statusEl) {
        statusEl.textContent = live
          ? `✓ Connected live to ${res.adapter} (${res.base_url}) · max_tokens ≥ ${res.max_tokens}. Returning to Studio…`
          : `Adapter switched to ${res.adapter} (${res.base_url}, currently offline) · max_tokens ≥ ${res.max_tokens}.`;
      }
      emitSemanticPacket({
        kind: "adapter_reconfigured",
        summary: live
          ? `Connected live to ${res.adapter} backend at ${res.base_url}.`
          : `Switched adapter to ${res.adapter} at ${res.base_url} (offline).`,
        priority: "polite",
        earcon: live ? "mount_ok" : "error",
      });
      if (typeof refreshShell === "function") await refreshShell();
      if (live) {
        if (activeBtn) {
          activeBtn.textContent = "✓ Connected!";
          activeBtn.disabled = false;
        }
        showBreadcrumb(`Connected live to ${res.adapter} (${res.base_url})!`);
        window.dispatchEvent(new CustomEvent("kvlink:backend-connected", { detail: res }));
        const delayMs =
          document.documentElement.dataset.a11yMotion === "reduce" ||
          window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches
            ? 180
            : 550;
        wizardAutoCloseTimer = setTimeout(() => {
          wizardAutoCloseTimer = null;
          closeSetupWizard();
          const tutDock = $("#tutorial-coach-dock");
          if (tutDock && !tutDock.classList.contains("hidden")) {
            $("#btn-tut-do-step")?.focus();
          }
        }, delayMs);
      } else if (activeBtn) {
        activeBtn.textContent = origLabel || "Use URL";
        activeBtn.disabled = false;
      }
    } catch (err) {
      if (activeBtn) {
        activeBtn.textContent = origLabel || "Connect";
        activeBtn.disabled = false;
      }
      if (statusEl) statusEl.textContent = `Reconfigure error: ${err.message}`;
      emitSemanticPacket({
        kind: "adapter_error",
        summary: `Adapter reconfiguration failed: ${err.message}`,
        priority: "assertive",
        earcon: "error",
      });
    }
  }

  async function openSetupWizard({ probePorts = true } = {}) {
    const ov = $("#setup-wizard-overlay");
    if (!ov) return;
    wizardPrevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    ov.classList.remove("hidden");
    syncOverlayInert();
    const body = $("#setup-wizard-probe-body");
    if (body) body.innerHTML = `<div class="muted-label">Probing local hardware &amp; loopback inference ports…</div>`;
    $("#btn-close-wizard")?.focus();
    announceLive("Hardware Quick-Setup Wizard opened.");
    try {
      const probe = await sdk.hardware.probe({ probePorts });
      renderSetupWizard(probe);
    } catch (err) {
      if (body) body.textContent = `Probe failed: ${err.message}`;
    }
  }

  function closeSetupWizard() {
    if (wizardAutoCloseTimer) {
      clearTimeout(wizardAutoCloseTimer);
      wizardAutoCloseTimer = null;
    }
    const ov = $("#setup-wizard-overlay");
    if (!ov || ov.classList.contains("hidden")) return;
    ov.classList.add("hidden");
    syncOverlayInert();
    if (wizardPrevFocus && typeof wizardPrevFocus.focus === "function") {
      wizardPrevFocus.focus();
    }
    wizardPrevFocus = null;
  }

  // -------------------------------------------------------------------------
  // 6. Wire DOM Listeners & Global Keyboard Shortcuts
  // -------------------------------------------------------------------------
  $("#backend-pill")?.addEventListener("click", () => openSetupWizard());
  $("#btn-open-setup-wizard")?.addEventListener("click", () => openSetupWizard());
  $("#btn-dismiss-offline-banner")?.addEventListener("click", () => {
    wizardBannerDismissed = true;
    $("#offline-setup-banner")?.classList.add("hidden");
    announceLive("Offline setup banner dismissed. Press the backend status button anytime to open Hardware Quick-Setup.");
  });
  $("#btn-close-wizard")?.addEventListener("click", () => closeSetupWizard());
  $("#btn-wizard-cancel")?.addEventListener("click", () => closeSetupWizard());
  $("#btn-wizard-reprobe")?.addEventListener("click", async () => {
    const body = $("#setup-wizard-probe-body");
    if (body) body.innerHTML = `<div class="muted-label">Re-probing hardware &amp; local ports…</div>`;
    const probe = await sdk.hardware.probe({ probePorts: true });
    renderSetupWizard(probe);
    announceLive(`Hardware re-probed: ${probe.live_backend_count || 0} local engines live.`);
  });
  $("#setup-wizard-form")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    await applyWizardAdapter();
  });
  $("#setup-wizard-overlay")?.addEventListener("click", (ev) => {
    if (ev.target === $("#setup-wizard-overlay")) closeSetupWizard();
  });
  $("#setup-wizard-overlay")?.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      closeSetupWizard();
    } else {
      trapFocusInModal($("#setup-wizard-overlay"), ev);
    }
  });

  // Voice & Audio Controls inside Composer + A11y Drawer
  $("#btn-voice-ptt")?.addEventListener("click", () => startPTT());
  $("#btn-voice-sr-mode")?.addEventListener("click", () => toggleSrPassThrough());
  $("#btn-voice-describe-view")?.addEventListener("click", () => describeCurrentView());
  $("#btn-voice-test-earcon")?.addEventListener("click", () => {
    earcons.play("mount_ok", { enabled: true });
    announceLive("Played confirmation earcon chime.");
  });

  $("#voice-provider-select")?.addEventListener("change", (ev) => {
    const pid = ev.target.value;
    voicePrefs = saveVoicePrefs({
      ...voicePrefs,
      providerId: pid,
      srPassThrough: pid === "sr_passthrough",
    });
    if (voicePrefs.srPassThrough) stopSpeaking();
    syncVoiceControlsUI();
    announceLive(`Voice provider set to ${pid}.`);
  });
  $("#voice-sr-passthrough-chk")?.addEventListener("change", (ev) => {
    toggleSrPassThrough(ev.target.checked);
  });
  $("#voice-tts-enabled-chk")?.addEventListener("change", (ev) => {
    voicePrefs = saveVoicePrefs({ ...voicePrefs, ttsEnabled: ev.target.checked });
    if (!voicePrefs.ttsEnabled) stopSpeaking();
    syncVoiceControlsUI();
  });
  $("#voice-earcons-chk")?.addEventListener("change", (ev) => {
    voicePrefs = saveVoicePrefs({ ...voicePrefs, earconsEnabled: ev.target.checked });
    syncVoiceControlsUI();
  });
  $("#voice-think-summary-chk")?.addEventListener("change", (ev) => {
    voicePrefs = saveVoicePrefs({ ...voicePrefs, readThinkingSummary: ev.target.checked });
    syncVoiceControlsUI();
  });

  // Global Blind-Friendly Hotkeys: Alt+D (Describe View), Alt+Shift+S (SR Pass-Through), Alt+V (PTT)
  document.addEventListener("keydown", (ev) => {
    if (ev.altKey && !ev.ctrlKey && !ev.metaKey) {
      const k = (ev.key || "").toLowerCase();
      if (k === "d" && !ev.shiftKey) {
        ev.preventDefault();
        describeCurrentView();
      } else if (k === "s" && ev.shiftKey) {
        ev.preventDefault();
        toggleSrPassThrough();
      } else if (k === "v" && !ev.shiftKey && voicePrefs.pttShortcutEnabled) {
        ev.preventDefault();
        startPTT();
      }
    }
  });

  syncVoiceControlsUI();

  const api = {
    openSetupWizard,
    closeSetupWizard,
    renderOfflineBanner,
    describeCurrentView,
    toggleSrPassThrough,
    startPTT,
    stopPTT,
    emitSemanticPacket,
    playEarcon: (kind) => earcons.play(kind, { enabled: voicePrefs.earconsEnabled }),
    stripThinkBlocksForSpeech: (txt, opts = {}) =>
      stripThinkBlocksForSpeech(txt, { readThinkingSummary: voicePrefs.readThinkingSummary, ...opts }),
    onAssistantDone({ content, thinkTokens = 0 }) {
      const spoken = stripThinkBlocksForSpeech(content, {
        thinkTokens,
        readThinkingSummary: voicePrefs.readThinkingSummary,
      });
      if (!spoken) return;
      emitSemanticPacket({
        kind: "assistant_done",
        summary: thinkTokens > 0 ? `Assistant replied (${thinkTokens} reasoning tokens filtered).` : "Assistant replied.",
        spoken,
        priority: "polite",
        earcon: "stream_done",
      });
    },
    getProviders: getSpeechProviders,
    getPrefs: () => ({ ...voicePrefs }),
    getLastPacket: () => packetHistory[0] || null,
    getPacketHistory: () => [...packetHistory],
    getLastEarcon: () => earcons.getLastPlayed(),
    getLastProbe: () => lastProbeData,
    isPttActive: () => pttActive,
  };

  if (typeof window !== "undefined") {
    window.KVLinkVoice = api;
  }
  return api;
}

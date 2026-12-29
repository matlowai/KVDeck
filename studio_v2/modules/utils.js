/**
 * KVDeck Studio v2 — Shared Formatters, Toast Helper & Honest Voice Orb Presentation
 */

export function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function fmtNum(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "n/a";
  return Number(n).toLocaleString("en-US");
}

export function fmtCtx(n) {
  if (!n || Number.isNaN(Number(n))) return "";
  const v = Number(n);
  if (v >= 1024 && v % 1024 === 0) return `${v / 1024}k ctx`;
  if (v >= 1000) return `${Math.round(v / 1000)}k ctx`;
  return `${v} ctx`;
}

export function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "n/a";
  const v = Number(ms);
  return v >= 1000 ? `${(v / 1000).toFixed(2)}s` : `${v.toFixed(0)} ms`;
}

export function shortHash(sha) {
  const s = String(sha || "").replace(/^sha256:/, "");
  return s ? s.slice(0, 12) : "—";
}

export function downloadJson(filename, obj) {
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

/** `more`: {button, run}, one thing that can be done about it. */
export function showToast(message, isError = false, more = null) {
  if (typeof document === "undefined") return;
  const host = document.getElementById("toast-region");
  if (!host) return;
  const el = document.createElement("div");
  el.className = `toast${isError ? " is-error" : ""}`;
  el.textContent = String(message || "");
  el.onclick = () => el.remove();
  if (more) {
    const act = document.createElement("button");
    act.type = "button";
    act.className = "btn btn-xs toast-act";
    act.textContent = more.button;
    act.onclick = more.run;
    el.appendChild(act);
  }
  host.appendChild(el);
  setTimeout(() => el.remove(), more ? 12000 : Math.min(12000, Math.max(3400, 60 * el.textContent.length)));  // long enough to read it, and to press the button
}

export function formatTierDisplay(capabilities) {
  if (capabilities?.deployment?.live === false) {
    return { label: "No model server", short: "No model server", hint: "Nobody answers until a model server runs. Your files, the editor and the terminal work.", level: 0 };
  }
  const tier = String(capabilities?.operational_tier || "tier_0_http");
  if (tier === "tier_2_direct_neural_audio") {
    return { label: "Tier 2 · Direct Neural Audio", short: "Loaded files are stored", hint: "This server stores your files and joins them for each question. It hears speech itself.", level: 2 };
  }
  if (tier === "tier_1_native_kv") {
    return { label: "Tier 1 · Native KV", short: "Loaded files are stored", hint: "This server stores your files and joins them for each question.", level: 1 };
  }
  return { label: "Tier 0 · HTTP Mode", short: "Loaded files go as text", hint: "This server cannot store files, so they go along as text with each question. KVDeck works all the same, only not faster.", level: 0 };
}

export function resolvePlatoEarPairing(capabilities, chimeraStatus, providerReceipt, topology = null) {
  if (topology?.audio_in?.pairing_label) {
    return String(topology.audio_in.pairing_label);
  }
  const candidates = [
    providerReceipt?.providers?.brain?.model_id,
    providerReceipt?.providers?.brain?.provider_id,
    chimeraStatus?.brain_model_id,
    chimeraStatus?.model_id,
    capabilities?.deployment?.model_id,
  ]
    .filter(Boolean)
    .map(String);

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
  topology = null,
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
      (perOrgan.ear === "live_neural" && perOrgan.brain === "live_neural") ||
      (topology?.audio_in?.live && topology?.brain?.active?.direct_audio_ready),
  );
  const isMouthLive = Boolean(
    isDirectAudioLive ||
      voiceSessionReady?.mouth_ready ||
      perOrgan.mouth === "live_neural" ||
      chimeraStatus?.per_organ_modes?.mouth === "live_neural" ||
      topology?.audio_out?.live,
  );

  const pairing = resolvePlatoEarPairing(capabilities, chimeraStatus, providerReceipt, topology);

  if (!isDirectAudioLive) {
    const effOrb = micMuted ? "muted" : speakerActive ? "speaking" : "check";
    const title = micMuted ? "Muted" : speakerActive ? "Speaking" : "Mic & AEC3 Check";
    const subtitle =
      voiceCaption && voiceCaption !== "Speak naturally — AEC3 and top-end limiting active."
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
    showSendTurn: echoMode === "push_to_talk" && !micMuted && !speakerActive && effOrb !== "thinking",
  };
}

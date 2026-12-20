/**
 * KVDeck Studio v2 — 8 WCAG Theme Manager & Calm UI Preferences
 */

export const THEME_STORAGE_KEY = "kvdeck_v2_theme";
export const DEV_MODE_STORAGE_KEY = "kvdeck_v2_dev_mode";
export const NEURAL_XRAY_STORAGE_KEY = "kvdeck_v2_neural_link_xray";
export const CLEAR_PROMPT_STORAGE_KEY = "kvdeck_v2_clear_prompt";
export const SHOW_VOICE_TRANSCRIPT_STORAGE_KEY = "kvdeck_v2_show_voice_transcript";
export const VOICE_GREETING_MODE_STORAGE_KEY = "kvdeck_v2_voice_greeting_mode";
export const VOICE_GREETING_TEXT_STORAGE_KEY = "kvdeck_v2_voice_greeting_text";
export const DEFAULT_VOICE_GREETING_MODE = "static";
export const DEFAULT_VOICE_GREETING_TEXT = "Yo! Ready when you are.";
export const VALID_VOICE_GREETING_MODES = new Set(["static", "llm_dynamic", "off"]);

export const STUDIO_THEMES = [
  {
    id: "obsidian-dark",
    name: "Obsidian Dark",
    mode: "dark",
    wcag: "AA",
    swatches: ["#0f0f11", "#1c1c21", "#34d399", "#ececf1"],
  },
  {
    id: "sage-light",
    name: "Sage Light",
    mode: "light",
    wcag: "AA",
    swatches: ["#eef5f0", "#ffffff", "#17684e", "#0f231c"],
  },
  {
    id: "evergreen-dark",
    name: "Evergreen Dark",
    mode: "dark",
    wcag: "AA",
    swatches: ["#0b1411", "#172822", "#6ee0b4", "#ebf5f0"],
  },
  {
    id: "midnight",
    name: "Midnight",
    mode: "dark",
    wcag: "AA",
    swatches: ["#0b0e14", "#151b28", "#38bdf8", "#e6edf7"],
  },
  {
    id: "manila",
    name: "Manila Paper",
    mode: "light",
    wcag: "AA",
    swatches: ["#f5efe4", "#fffdf7", "#8f4005", "#1c1712"],
  },
  {
    id: "archmage-dark",
    name: "Archmage Dark",
    mode: "dark",
    wcag: "AA",
    swatches: ["#070b18", "#15213d", "#63b3f7", "#f5b82e"],
  },
  {
    id: "hc-dark",
    name: "High-Contrast Dark",
    mode: "dark",
    wcag: "AAA",
    swatches: ["#000000", "#121926", "#7dd3fc", "#ffffff"],
  },
  {
    id: "hc-light",
    name: "High-Contrast Light",
    mode: "light",
    wcag: "AAA",
    swatches: ["#ffffff", "#f1f5f9", "#00449e", "#000000"],
  },
];

export const VALID_THEME_IDS = new Set(STUDIO_THEMES.map((t) => t.id));

export function getSavedTheme() {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(THEME_STORAGE_KEY) : null;
    if (raw && VALID_THEME_IDS.has(raw)) return raw;
  } catch {
    // ignore storage error
  }
  return "obsidian-dark";
}

export function applyTheme(themeId) {
  const safeId = VALID_THEME_IDS.has(themeId) ? themeId : "obsidian-dark";
  if (typeof document !== "undefined") {
    document.documentElement.setAttribute("data-theme", safeId);
  }
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(THEME_STORAGE_KEY, safeId);
    }
  } catch {
    // ignore
  }
  return safeId;
}

export function getDevMode() {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(DEV_MODE_STORAGE_KEY) : null;
    if (raw === "on" || raw === "true") return true;
  } catch {
    // ignore
  }
  return false;
}

export function applyDevMode(enabled) {
  const on = Boolean(enabled);
  if (typeof document !== "undefined" && document.body) {
    document.body.setAttribute("data-dev-mode", on ? "on" : "off");
  }
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(DEV_MODE_STORAGE_KEY, on ? "on" : "off");
    }
  } catch {
    // ignore
  }
  return on;
}

export function getClearPromptOnSubmit() {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(CLEAR_PROMPT_STORAGE_KEY) : null;
    if (raw === "false") return false;
  } catch {
    // ignore
  }
  return true;
}

export function setClearPromptOnSubmit(enabled) {
  const on = Boolean(enabled);
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(CLEAR_PROMPT_STORAGE_KEY, on ? "true" : "false");
    }
  } catch {
    // ignore
  }
  return on;
}

export function getShowVoiceTranscript() {
  try {
    const raw =
      typeof localStorage !== "undefined" ? localStorage.getItem(SHOW_VOICE_TRANSCRIPT_STORAGE_KEY) : null;
    if (raw === "false") return false;
  } catch {
    // ignore
  }
  return true;
}

export function setShowVoiceTranscript(enabled) {
  const on = Boolean(enabled);
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(SHOW_VOICE_TRANSCRIPT_STORAGE_KEY, on ? "true" : "false");
    }
  } catch {
    // ignore
  }
  return on;
}

export function getVoiceGreetingMode() {
  try {
    const raw =
      typeof localStorage !== "undefined" ? localStorage.getItem(VOICE_GREETING_MODE_STORAGE_KEY) : null;
    if (raw && VALID_VOICE_GREETING_MODES.has(raw)) return raw;
  } catch {
    // ignore
  }
  return DEFAULT_VOICE_GREETING_MODE;
}

export function setVoiceGreetingMode(mode) {
  const safe = VALID_VOICE_GREETING_MODES.has(mode) ? mode : DEFAULT_VOICE_GREETING_MODE;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(VOICE_GREETING_MODE_STORAGE_KEY, safe);
    }
  } catch {
    // ignore
  }
  return safe;
}

export function getVoiceGreetingText() {
  try {
    const raw =
      typeof localStorage !== "undefined" ? localStorage.getItem(VOICE_GREETING_TEXT_STORAGE_KEY) : null;
    if (raw && raw.trim()) return raw.trim().slice(0, 240);
  } catch {
    // ignore
  }
  return DEFAULT_VOICE_GREETING_TEXT;
}

export function setVoiceGreetingText(text) {
  const clean = String(text || "").trim().slice(0, 240) || DEFAULT_VOICE_GREETING_TEXT;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(VOICE_GREETING_TEXT_STORAGE_KEY, clean);
    }
  } catch {
    // ignore
  }
  return clean;
}

export function getNeuralLinkXray() {
  try {
    const raw =
      typeof localStorage !== "undefined" ? localStorage.getItem(NEURAL_XRAY_STORAGE_KEY) : null;
    if (raw === "on" || raw === "true") return true;
  } catch {
    // ignore
  }
  return false;
}

export function setNeuralLinkXray(enabled) {
  const on = Boolean(enabled);
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(NEURAL_XRAY_STORAGE_KEY, on ? "on" : "off");
    }
  } catch {
    // ignore
  }
  return on;
}

export function initThemeAndPrefs() {
  const theme = applyTheme(getSavedTheme());
  const devMode = applyDevMode(getDevMode());
  const neuralLinkXray = getNeuralLinkXray();
  const clearPrompt = getClearPromptOnSubmit();
  const showVoiceTranscript = getShowVoiceTranscript();
  const voiceGreetingMode = getVoiceGreetingMode();
  const voiceGreetingText = getVoiceGreetingText();
  return {
    theme,
    devMode,
    neuralLinkXray,
    clearPrompt,
    showVoiceTranscript,
    voiceGreetingMode,
    voiceGreetingText,
  };
}

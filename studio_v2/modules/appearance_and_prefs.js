/**
 * KVDeck Studio v2 — Wave E.2 Appearance Hex/Width, Searchable Shortcuts,
 * Notifications, General Workflow/Permissions & Per-Project Skills Token Budget.
 */
import { computeProjectBudgetBars, createProjectsSkillsUiController } from "./projects_skills_ui.js";
import { STUDIO_THEMES, applyTheme, getSavedTheme } from "./theme_manager.js";
import { escapeHtml, showToast } from "./utils.js";

export { computeProjectBudgetBars };

export const APPEARANCE_PREFS_KEY = "kvdeck_v2_appearance_prefs";
export const SHORTCUTS_PREFS_KEY = "kvdeck_v2_shortcuts";
export const NOTIFY_PREFS_KEY = "kvdeck_v2_notifications";
export const WORKFLOW_PREFS_KEY = "kvdeck_v2_workflow_prefs";

const HEX_RE = /^#[0-9a-fA-F]{6}$/;

export const DEFAULT_APPEARANCE_PREFS = {
  chatSteps: "default", chatWidth: "default", contrast: "default",
  fontFamily: "system", fontSizePx: 15, bgHex: "", fgHex: "", accentHex: "",
};

export const DEFAULT_SHORTCUTS = [
  { id: "cmd_palette", label: "Command Palette", keys: "Ctrl+K", category: "Navigation" },
  { id: "settings", label: "Open Settings", keys: "Ctrl+/", category: "Navigation" },
  { id: "file_search", label: "Open a File by its Name", keys: "Ctrl+P", category: "Navigation" },
  { id: "cmd_palette_alt", label: "Command Palette (Extended)", keys: "Ctrl+Shift+P", category: "Navigation" },
  { id: "go_definition", label: "Where a name is defined, or with Shift all places with it", keys: "F12", category: "Workspace" },
  { id: "go_symbols", label: "Functions of the open file", keys: "Ctrl+Shift+O", category: "Workspace" },
  { id: "go_back", label: "Back to where you were in the code", keys: "Alt+Left", category: "Workspace" },
  { id: "terminal", label: "Terminal", keys: "Ctrl+`", category: "Workspace" },
  { id: "maximize_pane", label: "Maximize Split Pane", keys: "Ctrl+Shift+M", category: "Workspace" },
  { id: "overview_hud", label: "Toggle Overview HUD", keys: "Ctrl+Alt+O", category: "Workspace" },
  { id: "incognito", label: "Toggle Incognito / Ephemeral Chat", keys: "Ctrl+Shift+I", category: "Privacy" },
  { id: "describe_view", label: "Describe Active View", keys: "Alt+D", category: "Accessibility" },
  { id: "sr_passthrough", label: "Toggle Screen-Reader Passthrough", keys: "Alt+Shift+S", category: "Accessibility" },
  { id: "prev_chat", label: "Previous Chat Thread", keys: "Alt+ArrowUp", category: "Threads" },
  { id: "next_chat", label: "Next Chat Thread", keys: "Alt+ArrowDown", category: "Threads" },
];

export const DEFAULT_NOTIFY_PREFS = { desktopEnabled: false, completionSound: true, volume: 0.6 };
export const DEFAULT_WORKFLOW_PREFS = {
  queuedMessages: "queue", sendKey: "enter",
  toolPerms: { file_access: "workspace_rw", terminal: "ask", mcp_webmcp: "ask", plugins: "allow_local" },
};

function readJson(key, fallback) {
  try {
    if (typeof localStorage === "undefined") return { ...fallback };
    const raw = localStorage.getItem(key);
    const parsed = raw ? JSON.parse(raw) : null;
    return parsed && typeof parsed === "object" ? { ...fallback, ...parsed } : { ...fallback };
  } catch { return { ...fallback }; }
}
function writeJson(key, val) {
  try { if (typeof localStorage !== "undefined") localStorage.setItem(key, JSON.stringify(val)); } catch {}
}
export function normalizeHex(val) {
  const s = String(val || "").trim();
  return HEX_RE.test(s) ? s.toLowerCase() : "";
}

/** Pure helper: compute CSS variables & body attributes for Appearance overrides. */
export function buildAppearanceCssVars(prefs = {}) {
  const p = { ...DEFAULT_APPEARANCE_PREFS, ...prefs };
  const vars = {};
  const bg = normalizeHex(p.bgHex);
  const fg = normalizeHex(p.fgHex);
  const acc = normalizeHex(p.accentHex);
  if (bg) vars["--canvas"] = bg;
  if (fg) vars["--text-1"] = fg;
  if (acc) vars["--emerald-hi"] = acc;
  const fs = Math.max(12, Math.min(20, Number(p.fontSizePx) || 15));
  vars["--v2-font-size"] = `${fs}px`;
  if (p.fontFamily === "mono") vars["--font-sans"] = "var(--font-mono)";
  else if (p.fontFamily === "serif") vars["--font-sans"] = "Georgia, 'Times New Roman', serif";
  return {
    vars,
    chatWidth: ["narrow", "default", "wide", "fill"].includes(p.chatWidth) ? p.chatWidth : "default",
    chatSteps: p.chatSteps === "verbose" ? "verbose" : "default",
    contrast: p.contrast === "strong" ? "strong" : "default",
    fontSizePx: fs,
  };
}

export function applyAppearancePrefs(prefs = {}) {
  const next = { ...DEFAULT_APPEARANCE_PREFS, ...prefs };
  const built = buildAppearanceCssVars(next);
  writeJson(APPEARANCE_PREFS_KEY, next);
  if (typeof document !== "undefined") {
    const root = document.documentElement;
    for (const k of ["--canvas", "--text-1", "--emerald-hi", "--font-sans", "--v2-font-size"]) {
      if (built.vars[k]) root.style.setProperty(k, built.vars[k]);
      else root.style.removeProperty(k);
    }
    if (document.body) {
      document.body.setAttribute("data-chat-width", built.chatWidth);
      document.body.setAttribute("data-chat-steps", built.chatSteps);
      document.body.setAttribute("data-contrast", built.contrast);
    }
  }
  return next;
}

export const getSavedAppearancePrefs = () => readJson(APPEARANCE_PREFS_KEY, DEFAULT_APPEARANCE_PREFS);

export function filterShortcuts(shortcuts = DEFAULT_SHORTCUTS, query = "") {
  const q = String(query || "").trim().toLowerCase();
  if (!q) return shortcuts;
  return shortcuts.filter((s) => `${s.label} ${s.keys} ${s.category}`.toLowerCase().includes(q));
}

export function rebindShortcutList(shortcuts = DEFAULT_SHORTCUTS, id, nextKeys) {
  const clean = String(nextKeys || "").trim();
  return clean ? shortcuts.map((s) => (s.id === id ? { ...s, keys: clean } : { ...s })) : shortcuts;
}

export function getSavedShortcuts() {
  try {
    if (typeof localStorage === "undefined") return DEFAULT_SHORTCUTS.map((s) => ({ ...s }));
    const overrides = JSON.parse(localStorage.getItem(SHORTCUTS_PREFS_KEY) || "{}");
    return DEFAULT_SHORTCUTS.map((s) => ({ ...s, keys: overrides[s.id] || s.keys }));
  } catch { return DEFAULT_SHORTCUTS.map((s) => ({ ...s })); }
}
export function saveShortcutOverrides(list) {
  const map = {};
  for (const s of list || []) map[s.id] = s.keys;
  writeJson(SHORTCUTS_PREFS_KEY, map);
}
export const getSavedNotifyPrefs = () => readJson(NOTIFY_PREFS_KEY, DEFAULT_NOTIFY_PREFS);
export function getSavedWorkflowPrefs() {
  const p = readJson(WORKFLOW_PREFS_KEY, DEFAULT_WORKFLOW_PREFS);
  p.toolPerms = { ...DEFAULT_WORKFLOW_PREFS.toolPerms, ...(p.toolPerms || {}) };
  return p;
}

export function createAppearanceAndPrefsController({
  state,
  onThemeChanged = () => {},
  onLayoutPrefsChanged = () => {},
  onPlayPreviewSound = () => {},
  onWorkflowChanged = () => {},
  onShortcutAction = () => {},
} = {}) {
  let appearance = applyAppearancePrefs(getSavedAppearancePrefs());
  let shortcuts = getSavedShortcuts();
  let notifyPrefs = getSavedNotifyPrefs();
  let workflowPrefs = getSavedWorkflowPrefs();
  let shortcutQuery = "";
  const projectsCtrl = createProjectsSkillsUiController();

  function renderGeneralAdditionsHtml() {
    const tp = workflowPrefs.toolPerms || DEFAULT_WORKFLOW_PREFS.toolPerms;
    return `
      <div class="subcard" style="margin-top:12px;">
        <div class="subcard-title"><span>Composer Workflow &amp; Tool Permissions</span></div>
        <div class="slot-grid">
          <label class="form-stack">
            <span class="muted-xs">Queued Messages</span>
            <select id="set-queued-messages" class="select select-sm">
              <option value="queue"${workflowPrefs.queuedMessages === "queue" ? " selected" : ""}>Queue while streaming</option>
              <option value="immediate"${workflowPrefs.queuedMessages === "immediate" ? " selected" : ""}>Send Immediately (SIGKV nudge)</option>
            </select>
          </label>
          <label class="form-stack">
            <span class="muted-xs">Send Key</span>
            <select id="set-send-key" class="select select-sm">
              <option value="enter"${workflowPrefs.sendKey === "enter" ? " selected" : ""}>Enter to Send (Shift+Enter newline)</option>
              <option value="ctrl_enter"${workflowPrefs.sendKey === "ctrl_enter" ? " selected" : ""}>Ctrl+Enter to Send</option>
            </select>
          </label>
        </div>
        <details style="margin-top:10px;">
          <summary class="muted-xs" style="cursor:pointer;font-weight:600;">Structured Tool Permissions Drill-Down</summary>
          <div class="slot-grid" style="margin-top:8px;">
            ${[
              ["file_access", "File Access", ["workspace_rw", "read_only", "ask"]],
              ["terminal", "Terminal", ["ask", "allow_safe", "deny"]],
              ["mcp_webmcp", "MCP / WebMCP", ["ask", "allow_read", "deny"]],
              ["plugins", "Plugins", ["allow_local", "ask", "deny"]],
            ]
              .map(
                ([key, lbl, choices]) => `
                <label class="form-stack">
                  <span class="muted-xs">${lbl}</span>
                  <select class="select select-sm" data-tool-perm="${key}">
                    ${choices.map((c) => `<option value="${c}"${tp[key] === c ? " selected" : ""}>${c}</option>`).join("")}
                  </select>
                </label>`,
              )
              .join("")}
          </div>
        </details>
      </div>`;
  }

  function bindGeneralAdditions(host) {
    host.querySelector("#set-queued-messages")?.addEventListener("change", (ev) => {
      workflowPrefs.queuedMessages = ev.target.value;
      writeJson(WORKFLOW_PREFS_KEY, workflowPrefs);
      onWorkflowChanged(workflowPrefs);
    });
    host.querySelector("#set-send-key")?.addEventListener("change", (ev) => {
      workflowPrefs.sendKey = ev.target.value;
      writeJson(WORKFLOW_PREFS_KEY, workflowPrefs);
      onWorkflowChanged(workflowPrefs);
    });
    host.querySelectorAll("[data-tool-perm]").forEach((sel) => {
      sel.addEventListener("change", () => {
        workflowPrefs.toolPerms[sel.dataset.toolPerm] = sel.value;
        writeJson(WORKFLOW_PREFS_KEY, workflowPrefs);
        onWorkflowChanged(workflowPrefs);
        showToast(`Permission ${sel.dataset.toolPerm} → ${sel.value}`);
      });
    });
  }

  function renderAppearanceTab(host) {
    if (!host) return;
    const currentTheme = getSavedTheme();
    host.innerHTML = `
      <div class="subcard">
        <div class="subcard-title"><span>Theme Palette</span><span class="pill pill-mono">${escapeHtml(currentTheme)}</span></div>
        <div class="theme-grid">
          ${STUDIO_THEMES.map(
            (t) => `<button type="button" class="theme-card${t.id === currentTheme ? " is-active" : ""}" data-app-theme="${escapeHtml(t.id)}">
              <div class="theme-swatches">${t.swatches.map((hex) => `<span class="theme-swatch" style="background:${hex}"></span>`).join("")}</div>
              <div class="theme-card-name">${escapeHtml(t.name)}</div>
            </button>`,
          ).join("")}
        </div>
      </div>

      <div class="subcard">
        <div class="subcard-title"><span>Conversation Layout &amp; Typography</span></div>
        <div class="slot-grid">
          <label class="form-stack"><span class="muted-xs">Conversation Steps</span>
            <select id="app-chat-steps" class="select select-sm">
              <option value="default"${appearance.chatSteps === "default" ? " selected" : ""}>Default (Calm)</option>
              <option value="verbose"${appearance.chatSteps === "verbose" ? " selected" : ""}>Verbose (Expand Reasoning)</option>
            </select>
          </label>
          <label class="form-stack"><span class="muted-xs">Conversation Width</span>
            <select id="app-chat-width" class="select select-sm">
              ${["narrow", "default", "wide", "fill"].map((w) => `<option value="${w}"${appearance.chatWidth === w ? " selected" : ""}>${w[0].toUpperCase() + w.slice(1)}</option>`).join("")}
            </select>
          </label>
          <label class="form-stack"><span class="muted-xs">Contrast</span>
            <select id="app-contrast" class="select select-sm">
              <option value="default"${appearance.contrast === "default" ? " selected" : ""}>Default</option>
              <option value="strong"${appearance.contrast === "strong" ? " selected" : ""}>Strong</option>
            </select>
          </label>
          <label class="form-stack"><span class="muted-xs">Font &amp; Size (${appearance.fontSizePx}px)</span>
            <div class="form-row">
              <select id="app-font-family" class="select select-sm">
                <option value="system"${appearance.fontFamily === "system" ? " selected" : ""}>System Sans</option>
                <option value="mono"${appearance.fontFamily === "mono" ? " selected" : ""}>Monospace</option>
                <option value="serif"${appearance.fontFamily === "serif" ? " selected" : ""}>Editorial Serif</option>
              </select>
              <input id="app-font-size" type="range" min="12" max="20" value="${appearance.fontSizePx}" />
            </div>
          </label>
        </div>
      </div>

      <div class="subcard">
        <div class="subcard-title">
          <span>Custom Color Overrides (Live Hex)</span>
          <button type="button" id="app-reset-hex" class="btn btn-ghost btn-xs">Reset Hex</button>
        </div>
        <div class="hex-picker-grid">
          ${[
            ["bgHex", "Background", "#0f0f11"],
            ["fgHex", "Foreground", "#ececf1"],
            ["accentHex", "Accent", "#34d399"],
          ]
            .map(([key, lbl, fb]) => {
              const cur = appearance[key] || fb;
              return `<label class="hex-field"><input type="color" class="hex-swatch-input" data-hex-color="${key}" value="${cur}" /><div><div class="muted-xs">${lbl}</div><input type="text" class="input input-sm mono" style="width:82px;padding:2px 6px;" data-hex-text="${key}" value="${escapeHtml(appearance[key] || "")}" placeholder="${fb}" /></div></label>`;
            })
            .join("")}
        </div>
        <pre class="code-preview-box"><span style="color:var(--sky)">async function</span> <span style="color:var(--emerald-hi)">mountBrick</span>(path) {
  <span style="color:var(--text-3)">// Live syntax preview with active tokens</span>
  <span style="color:var(--amber)">return</span> api.mountFile(path, <span style="color:var(--emerald-hi)">"T1"</span>);
}</pre>
      </div>`;

    const commitApp = (patch) => {
      appearance = applyAppearancePrefs({ ...appearance, ...patch });
      state.chatWidth = appearance.chatWidth;
      state.chatSteps = appearance.chatSteps;
      onLayoutPrefsChanged({ chatWidth: appearance.chatWidth, chatSteps: appearance.chatSteps });
    };
    host.querySelectorAll("[data-app-theme]").forEach((b) =>
      b.addEventListener("click", () => {
        const chosen = applyTheme(b.dataset.appTheme);
        state.theme = chosen;
        onThemeChanged(chosen);
        renderAppearanceTab(host);
      }),
    );
    host.querySelector("#app-chat-steps")?.addEventListener("change", (e) => commitApp({ chatSteps: e.target.value }));
    host.querySelector("#app-chat-width")?.addEventListener("change", (e) => commitApp({ chatWidth: e.target.value }));
    host.querySelector("#app-contrast")?.addEventListener("change", (e) => commitApp({ contrast: e.target.value }));
    host.querySelector("#app-font-family")?.addEventListener("change", (e) => commitApp({ fontFamily: e.target.value }));
    host.querySelector("#app-font-size")?.addEventListener("input", (e) => {
      commitApp({ fontSizePx: Number(e.target.value) });
    });
    host.querySelectorAll("[data-hex-color]").forEach((inp) =>
      inp.addEventListener("input", () => {
        commitApp({ [inp.dataset.hexColor]: inp.value });
        const txt = host.querySelector(`[data-hex-text="${inp.dataset.hexColor}"]`);
        if (txt) txt.value = inp.value;
      }),
    );
    host.querySelectorAll("[data-hex-text]").forEach((inp) =>
      inp.addEventListener("change", () => {
        const clean = normalizeHex(inp.value);
        commitApp({ [inp.dataset.hexText]: clean });
      }),
    );
    host.querySelector("#app-reset-hex")?.addEventListener("click", () => {
      commitApp({ bgHex: "", fgHex: "", accentHex: "" });
      renderAppearanceTab(host);
      showToast("Reset custom hex overrides");
    });
  }

  function renderShortcutsTab(host) {
    if (!host) return;
    const rows = filterShortcuts(shortcuts, shortcutQuery);
    host.innerHTML = `
      <div class="subcard">
        <div class="subcard-title">
          <span>Keyboard Shortcuts</span>
          <button type="button" id="sc-reset-btn" class="btn btn-ghost btn-xs">Reset Defaults</button>
        </div>
        <input id="sc-search" type="search" class="input input-sm" value="${escapeHtml(shortcutQuery)}" placeholder="Search shortcuts (e.g. Overview, Maximize, File)…" />
        <div class="item-list" style="margin-top:10px;display:flex;flex-direction:column;gap:6px;">
          ${rows
            .map(
              (s) => `<div class="setting-row">
                <div><div class="setting-row-title">${escapeHtml(s.label)}</div><div class="setting-row-desc">${escapeHtml(s.category)}</div></div>
                <div class="popover-row">
                  <span class="pill pill-mono">${escapeHtml(s.keys)}</span>
                  <button type="button" class="btn btn-ghost btn-xs" data-rebind-sc="${escapeHtml(s.id)}">Rebind</button>
                </div>
              </div>`,
            )
            .join("")}
        </div>
      </div>`;
    host.querySelector("#sc-search")?.addEventListener("input", (e) => {
      shortcutQuery = e.target.value;
      renderShortcutsTab(host);
    });
    host.querySelector("#sc-reset-btn")?.addEventListener("click", () => {
      shortcuts = DEFAULT_SHORTCUTS.map((s) => ({ ...s }));
      saveShortcutOverrides(shortcuts);
      renderShortcutsTab(host);
      showToast("Reset shortcuts to defaults");
    });
    host.querySelectorAll("[data-rebind-sc]").forEach((btn) =>
      btn.addEventListener("click", () => {
        const id = btn.dataset.rebindSc;
        const cur = shortcuts.find((x) => x.id === id)?.keys || "";
        const next = window.prompt(`Enter new key combo for ${id}:`, cur);
        if (!next || !next.trim()) return;
        shortcuts = rebindShortcutList(shortcuts, id, next.trim());
        saveShortcutOverrides(shortcuts);
        renderShortcutsTab(host);
        showToast(`Shortcut updated → ${next.trim()}`);
      }),
    );
  }

  function renderNotificationsTab(host) {
    if (!host) return;
    host.innerHTML = `
      <div class="setting-row">
        <div>
          <div class="setting-row-title">Desktop Notifications</div>
          <div class="setting-row-desc">Show OS notification when long-running agent tasks finish in background.</div>
        </div>
        <input id="notif-desktop" type="checkbox"${notifyPrefs.desktopEnabled ? " checked" : ""} />
      </div>
      <div class="setting-row">
        <div>
          <div class="setting-row-title">Agent Completion Sound (<code>sfx_synth</code>)</div>
          <div class="setting-row-desc">Procedural Web Audio chime when an assistant turn completes.</div>
        </div>
        <input id="notif-sound" type="checkbox"${notifyPrefs.completionSound ? " checked" : ""} />
      </div>
      <div class="subcard">
        <div class="subcard-title">
          <span>Notification Volume (${Math.round((notifyPrefs.volume || 0.6) * 100)}%)</span>
          <button type="button" id="notif-test-sound" class="btn btn-secondary btn-xs">Test Chime</button>
        </div>
        <input id="notif-volume" type="range" min="0" max="1" step="0.05" value="${Number(notifyPrefs.volume ?? 0.6)}" style="width:100%;" />
      </div>`;
    host.querySelector("#notif-desktop")?.addEventListener("change", (e) => {
      notifyPrefs.desktopEnabled = e.target.checked;
      writeJson(NOTIFY_PREFS_KEY, notifyPrefs);
      if (e.target.checked && typeof Notification !== "undefined" && Notification.permission === "default") {
        Notification.requestPermission().catch(() => {});
      }
    });
    host.querySelector("#notif-sound")?.addEventListener("change", (e) => {
      notifyPrefs.completionSound = e.target.checked;
      writeJson(NOTIFY_PREFS_KEY, notifyPrefs);
    });
    host.querySelector("#notif-volume")?.addEventListener("input", (e) => {
      notifyPrefs.volume = Number(e.target.value);
      writeJson(NOTIFY_PREFS_KEY, notifyPrefs);
    });
    host.querySelector("#notif-test-sound")?.addEventListener("click", () => onPlayPreviewSound());
  }

  function wire() {
    if (typeof window === "undefined") return;
    window.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && !ev.shiftKey && ev.key.toLowerCase() === "p") {
        ev.preventDefault();
        onShortcutAction("file_search");
      } else if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && ev.key.toLowerCase() === "p") {
        ev.preventDefault();
        onShortcutAction("cmd_palette_alt");
      } else if (ev.ctrlKey && !ev.altKey && !ev.shiftKey && (ev.code === "Backquote" || ev.key === "`")) { // by its place too: on some keyboards it is another sign
        [ev.preventDefault(), onShortcutAction("terminal")];
      } else if (ev.altKey && (ev.key === "ArrowUp" || ev.key === "ArrowDown")) {
        ev.preventDefault();
        onShortcutAction(ev.key === "ArrowUp" ? "prev_chat" : "next_chat");
      }
    });
  }

  return {
    wire,
    getWorkflowPrefs: () => workflowPrefs,
    getNotifyPrefs: () => notifyPrefs,
    renderGeneralAdditionsHtml,
    bindGeneralAdditions,
    renderAppearanceTab,
    renderShortcutsTab,
    renderNotificationsTab,
    renderProjectsTab: projectsCtrl.renderProjectsTab,
  };
}

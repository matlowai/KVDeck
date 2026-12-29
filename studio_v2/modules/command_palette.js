/**
 * KVDeck Studio v2 — Global Ctrl+K Fuzzy Command Palette
 */
import { findFiles, splitQuery } from "./quick_open.js";
import { STUDIO_THEMES } from "./theme_manager.js";
import { V2_TUTORIALS } from "./tutorial_scripts.js";
import { escapeHtml } from "./utils.js";

/** Pure fuzzy filter matching label, category, keywords, or shortcut. */
export function fuzzyFilterCommands(commands = [], rawQuery = "") {
  const q = String(rawQuery || "").trim().toLowerCase();
  if (!q) return commands.slice(0, 20);
  const terms = q.split(/\s+/).filter(Boolean);
  const scored = [];
  for (const cmd of commands) {
    const hay = `${cmd.label || ""} ${cmd.category || ""} ${cmd.keywords || ""} ${cmd.shortcut || ""}`.toLowerCase();
    let score = 0;
    let ok = true;
    for (const term of terms) {
      const idx = hay.indexOf(term);
      if (idx === -1) {
        ok = false;
        break;
      }
      score += idx === 0 ? 10 : String(cmd.label || "").toLowerCase().includes(term) ? 5 : 2;
    }
    if (ok) scored.push({ cmd, score });
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.map((s) => s.cmd).slice(0, 20);
}

export function createCommandPaletteController({
  state,
  onSwitchDoor,
  onOpenWorkspace,
  onSwapSoul,
  onApplyTheme,
  onStartTutorial,
  onToggleEphemeral,
  onOpenSettings,
  onToggleVoice,
  onToggleSrPassthrough,
  onDescribeView,
  files = async () => ({ paths: [], lately: [] }), // the files of the project, for Ctrl+P
  symbols = async () => [], // what begins in the open file, for Ctrl+Shift+O
  onOpenFile,
  onSearchFiles,
  onTerminal,
} = {}) {
  const $ = (id) => document.getElementById(id);
  let open = false;
  let filtered = [];
  let selectedIdx = 0;
  let known = null; // {paths, lately} while files are looked for, null for commands
  let more = 0;
  let given = null; // a list that another part of the page wants to have one of picked
  let begins = null; // the symbols, while they are looked for with "@"

  /** In both the same list: commands, or files. A ">" before the words asks for commands, as in VS Code. */
  function look(text) {
    selectedIdx = 0;
    more = 0;
    if (given || (known && text.startsWith("@"))) {
      const words = text.replace(/^@/, "").toLowerCase().split(/\s+/).filter(Boolean);
      const all = (given || begins || []).filter((c) => words.every((w) => `${c.label} ${c.category}`.toLowerCase().includes(w)));
      more = Math.max(0, all.length - 200); // rows that stand in the page at once without delay
      filtered = all.slice(0, 200);
      if (!given && !begins) symbols().then((got) => { begins = got; if (open && !given && $("cmd-palette-input")?.value === text) look(text); });
    } else if (!known || text.startsWith(">")) filtered = fuzzyFilterCommands(buildCommands(), text.replace(/^>/, ""));
    else {
      const { words, line, column } = splitQuery(text);
      const all = findFiles(known.paths, words, known.lately);
      more = Math.max(0, all.length - 50); // nobody reads further down, a few more letters are quicker
      filtered = all.slice(0, 50).map((path) => ({
        label: path.split("/").pop() + (line ? `:${line}` : ""), category: path.split("/").slice(0, -1).join("/") || "/",
        action: () => onOpenFile?.(path, line ? { line, column } : {}),
      }));
    }
    renderList();
  }

  function buildCommands() {
    const base = [
      { id: "door:chat", label: "Calm Chat", category: "Doors", keywords: "chat new", action: () => onSwitchDoor?.("chat") },
      { id: "door:memory", label: "Memory Lab (KV-as-RAM & .kvcore/)", category: "Doors", keywords: "memory kvcore bricks", action: () => onSwitchDoor?.("memory") },
      { id: "door:compare", label: "Live Compare Arena", category: "Doors", keywords: "compare arena elo", action: () => onSwitchDoor?.("compare") },
      { id: "door:mission-control", label: "Mission Control (Plugin Seam & HITL Inbox)", category: "Doors", keywords: "mission control arcs hitl triage lab-ops beads", action: () => onSwitchDoor?.("mission-control") },
      { id: "door:tools", label: "Tools, WebMCP & Companion KB", category: "Doors", keywords: "tools webmcp kb packs", action: () => onSwitchDoor?.("tools") },
      { id: "door:guardrails", label: "Guardrails & Security Audit", category: "Doors", keywords: "guardrails audit security ro rw", action: () => onSwitchDoor?.("guardrails") },
      { id: "files:open", label: "Open a file by its name", category: "Files", keywords: "quick open go to", shortcut: "Ctrl+P", action: () => openPalette("files") },
      { id: "files:search", label: "Search in all files", category: "Files", keywords: "find text grep", shortcut: "Ctrl+Shift+F", action: () => onSearchFiles?.() },
      { id: "files:replace", label: "Replace in all files", category: "Files", keywords: "rename exchange", shortcut: "Ctrl+Shift+H", action: () => onSearchFiles?.(true) },
      { id: "files:symbols", label: "Functions of the open file", category: "Files", keywords: "symbols outline methods classes go to", shortcut: "Ctrl+Shift+O", action: () => openPalette("symbols") },
      { id: "files:terminal", label: "Terminal", category: "Files", keywords: "shell console bash output commands", shortcut: "Ctrl+`", action: () => onTerminal?.() },
      { id: "ws:chronicler", label: "Chronicler Manuscript (Prose + Craft)", category: "Workspaces", keywords: "novel book chronicler craft", action: () => onOpenWorkspace?.("chronicler") },
      { id: "ws:code_ide", label: "Files and code", category: "Workspaces", keywords: "code editor ide workbench tree search", action: () => onOpenWorkspace?.("code_ide") },
      { id: "ws:graph", label: "Knowledge Graph Explorer", category: "Workspaces", keywords: "graph entities sandbox", action: () => onOpenWorkspace?.("graph_explorer") },
      { id: "ws:3d", label: "Spatial Lens 3D Bus", category: "Workspaces", keywords: "3d spatial bus gpu", action: () => onOpenWorkspace?.("spatial_lens") },
      ...[["btn-hairline-coding-agent", "Coding agent on or off", "agent write files run commands"], ["btn-hairline-tools", "Tools in the chat on or off", "kv webmcp catalog"],
        ["btn-hairline-policy", "Your loaded files, or only the conversation", "context policy legacy"], ["btn-hairline-sync", "Load changed files now (Sync KV)", "sync memory"],
        ["btn-hairline-undo", "Undo the last step", "undo back"], ["btn-rail-automations", "Automations", "scheduled jobs"], ["btn-chat-toggle-split", "Files and changes beside the talk", "split side pane review preview"],
        ["btn-chat-overview", "Overview", "hud status"]].map(([id, label, keywords]) => ({ id: `press:${id}`, label, category: "Actions", keywords, action: () => $(id)?.click() })),
      { id: "act:ephemeral", label: "Toggle Ephemeral / Incognito Chat", category: "Actions", shortcut: "Ctrl+Shift+I", keywords: "incognito temp privacy", action: () => onToggleEphemeral?.() },
      { id: "act:voice", label: "Launch Direct Neural Audio Voice Orb", category: "Actions", keywords: "voice mic platoear", action: () => onToggleVoice?.() },
      { id: "act:sr", label: "Toggle Screen-Reader Passthrough", category: "Accessibility", shortcut: "Alt+Shift+S", keywords: "a11y blind screen reader", action: () => onToggleSrPassthrough?.() },
      { id: "act:describe", label: "Describe Current View (A11y)", category: "Accessibility", shortcut: "Alt+D", keywords: "describe view announce", action: () => onDescribeView?.() },
      { id: "act:settings", label: "Open Settings Modal", category: "Actions", shortcut: "Ctrl+/", keywords: "settings preferences", action: () => onOpenSettings?.("general") },
    ];
    for (const p of state.presets || []) {
      const id = p.soul_id || p.id || String(p);
      const name = p.name || id;
      base.push({
        id: `soul:${id}`,
        label: `Swap Soul → ${name}`,
        category: "Souls (01_soul)",
        keywords: `soul persona ${id}`,
        action: () => onSwapSoul?.(id),
      });
    }
    for (const t of STUDIO_THEMES) {
      base.push({
        id: `theme:${t.id}`,
        label: `Theme → ${t.name}`,
        category: "Themes",
        keywords: `theme color ${t.id} ${t.mode} ${t.wcag}`,
        action: () => onApplyTheme?.(t.id),
      });
    }
    for (const tut of V2_TUTORIALS) {
      base.push({
        id: `tut:${tut.id}`,
        label: `Tutorial: ${tut.title}`,
        category: "Guided Tutorials",
        keywords: `tutorial penguin demo ${tut.summary}`,
        action: () => onStartTutorial?.(tut.id, { runMode: "watch" }),
      });
    }
    return base;
  }

  function renderList() {
    const listEl = $("cmd-palette-list");
    if (!listEl) return;
    if (!filtered.length) {
      listEl.innerHTML = `<div class="muted-xs" style="padding:12px;">${given || begins ? "Nothing with this name." : known ? "No file with this name." : "No matching commands."}</div>`;
      return;
    }
    listEl.innerHTML = filtered
      .map(
        (c, i) => `
        <button type="button" class="cmd-item${i === selectedIdx ? " is-selected" : ""}" data-cmd-idx="${i}">
          <div>
            <div class="cmd-item-label">${escapeHtml(c.label)}</div>
            <div class="muted-xs">${escapeHtml(c.category)}</div>
          </div>
          ${c.shortcut ? `<span class="pill pill-mono">${escapeHtml(c.shortcut)}</span>` : ""}
        </button>`,
      )
      .join("") + (more ? `<div class="muted-xs" style="padding:8px 12px;">${more.toLocaleString()} more. Type more letters.</div>` : "");
    listEl.querySelector?.(".is-selected")?.scrollIntoView?.({ block: "nearest" });
  }

  /** `what`: "commands", "files", "symbols", or a list [{label, category, action}] with `hint` in the empty field. */
  async function openPalette(what = "commands", hint = "") {
    [known, given, begins] = [null, Array.isArray(what) ? what : null, null];
    if (!given && what !== "commands") known = await files();
    if (what === "symbols") begins = await symbols();
    open = true;
    const bd = $("cmd-palette-backdrop");
    const inp = $("cmd-palette-input");
    if (bd) {
      bd.classList.remove("is-hidden");
      bd.setAttribute("aria-hidden", "false");
    }
    const text = what === "symbols" ? "@" : "";
    look(text);
    if (inp) {
      inp.placeholder = hint || (known ? "Name of a file. :42 goes to a line, @ finds functions of the open file, > commands" : "Commands, places, themes");
      inp.value = text;
      inp.focus();
    }
  }

  function closePalette() {
    open = false;
    const bd = $("cmd-palette-backdrop");
    if (bd) {
      bd.classList.add("is-hidden");
      bd.setAttribute("aria-hidden", "true");
    }
  }

  function runSelected(idx = selectedIdx) {
    const picked = filtered[idx];
    if (!picked) return;
    closePalette();
    picked.action?.();
  }

  function wire() {
    $("cmd-palette-backdrop")?.addEventListener("click", (ev) => {
      if (ev.target.id === "cmd-palette-backdrop") closePalette();
    });
    $("cmd-palette-input")?.addEventListener("input", (ev) => {
      look(ev.target.value);
    });
    $("cmd-palette-input")?.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        selectedIdx = filtered.length ? (selectedIdx + 1) % filtered.length : 0;
        renderList();
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        selectedIdx = filtered.length ? (selectedIdx - 1 + filtered.length) % filtered.length : 0;
        renderList();
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        runSelected();
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        closePalette();
      }
    });
    $("cmd-palette-list")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-cmd-idx]");
      if (btn) runSelected(Number(btn.dataset.cmdIdx));
    });
    window.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        if (open) closePalette();
        else openPalette();
      } else if (ev.key === "Escape" && open) {
        closePalette();
      }
    });
  }

  return { open: openPalette, pick: openPalette, close: closePalette, isOpen: () => open, wire };
}

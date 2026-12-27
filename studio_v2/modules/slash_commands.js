/**
 * The `/` commands of the page, in words for people, and `@path` for files.
 */
import { escapeHtml } from "./utils.js";

export const SLASH_COMMANDS = [
  { cmd: "/mount", args: "<file>", desc: "Load a file, so that the model has it in front of it", kind: "kv" },
  { cmd: "/unmount", args: "<file>", desc: "Take a loaded file out. The file itself stays as it is", kind: "kv" },
  { cmd: "/kql", args: "<query>", desc: "Look something up in the project's index, with a line of SQL (reads only)", kind: "kv" },
  { cmd: "/lens", args: "<lens_id>", desc: "Turn on a saved view of the project", kind: "kv" },
  { cmd: "/soul", args: "<preset>", desc: "Change how the model speaks. What it remembers stays", kind: "memory" },
  { cmd: "/retcon", args: "<key>", desc: "Cross out a remembered fact, so that it no longer counts", kind: "memory" },
  { cmd: "/compare", args: "", desc: "Ask two models or settings side by side", kind: "door" },
  { cmd: "/council", args: "<question>", desc: "Compare answers without seeing which model wrote them", kind: "organ" },
  { cmd: "/voice", args: "", desc: "Talk instead of typing", kind: "organ" },
  { cmd: "/sigkv", args: "<hint>", desc: "Give the answer a hint while it is being written", kind: "organ" },
  { cmd: "/sleep", args: "", desc: "Tidy up what is remembered", kind: "memory" },
  { cmd: "/guardrails", args: "", desc: "What models may see and do here", kind: "door" },
  { cmd: "/tutorials", args: "", desc: "Start the guided tour", kind: "help" },
  { cmd: "/chronicler", args: "", desc: "Open the workspace for writing", kind: "workspace" },
  { cmd: "/code", args: "", desc: "Open the code editor", kind: "workspace" },
  { cmd: "/graph", args: "", desc: "Open the map of the project", kind: "workspace" },
  { cmd: "/3d", args: "", desc: "Look at the loaded files in 3D", kind: "workspace" },
];

export function filterSlashCommands(rawInput = "") {
  const trimmed = String(rawInput || "").trimStart();
  if (!trimmed.startsWith("/")) return [];
  const head = trimmed.split(/\s+/, 1)[0].toLowerCase();
  return SLASH_COMMANDS.filter(
    (c) => c.cmd.startsWith(head) || c.desc.toLowerCase().includes(head.slice(1)),
  );
}

export function extractAtPathQuery(text = "", cursorPos = null) {
  const s = String(text || "");
  const pos = cursorPos == null ? s.length : Math.min(s.length, Math.max(0, Number(cursorPos)));
  const before = s.slice(0, pos);
  const m = before.match(/(?:^|\s)@("[^"\n]*|[^\s@]*)$/);
  if (!m) return null;
  return {
    query: m[1].replace(/^"/, ""),
    startIndex: pos - m[1].length - 1,
    endIndex: pos,
  };
}

/** How a file is named in a question. One with blanks in it needs quotes, or only its first word would count. */
export function atName(path) {
  return /\s/.test(path) ? `@"${path}"` : `@${path}`;
}

export function filterWorkspacePaths(files = [], query = "") {
  const q = String(query || "").toLowerCase();
  const paths = (files || [])
    .map((f) => (typeof f === "string" ? f : f?.path || ""))
    .filter(Boolean);
  if (!q) return paths.slice(0, 12);
  return paths.filter((p) => p.toLowerCase().includes(q)).slice(0, 12);
}

export function parseSlashInvocation(text = "") {
  const trimmed = String(text || "").trim();
  if (!trimmed.startsWith("/")) return null;
  const sp = trimmed.indexOf(" ");
  const cmd = (sp === -1 ? trimmed : trimmed.slice(0, sp)).toLowerCase();
  const arg = sp === -1 ? "" : trimmed.slice(sp + 1).trim();
  const known = SLASH_COMMANDS.find((c) => c.cmd === cmd);
  if (!known) return null;
  return { cmd, arg, meta: known };
}

export function createSlashComposerController({
  state,
  onDispatchSlash,
  onMountAtPath,
  onSyncComposerButtons,
} = {}) {
  const $ = (id) => document.getElementById(id);
  let mode = null; // "slash" | "at" | null
  let items = [];
  let selectedIdx = 0;
  let lastAtRange = null;

  function hide() {
    mode = null;
    items = [];
    selectedIdx = 0;
    lastAtRange = null;
    $("slash-menu")?.classList.add("is-hidden");
    $("at-path-menu")?.classList.add("is-hidden");
  }

  function renderSlashMenu() {
    const el = $("slash-menu");
    if (!el) return;
    if (mode !== "slash" || !items.length) {
      el.classList.add("is-hidden");
      return;
    }
    el.classList.remove("is-hidden");
    el.innerHTML =
      `<div class="slash-menu-hdr"><span>Direct organ · skips agent</span><span class="mono muted-xs">↑↓ · Enter · Esc</span></div>` +
      items
        .map(
          (c, i) => `
          <button type="button" class="slash-item${i === selectedIdx ? " is-selected" : ""}" data-slash-idx="${i}">
            <span class="slash-cmd mono">${escapeHtml(c.cmd)}${c.args ? ` <span class="muted-xs">${escapeHtml(c.args)}</span>` : ""}</span>
            <span class="slash-desc">${escapeHtml(c.desc)}</span>
          </button>`,
        )
        .join("");
  }

  function renderAtMenu() {
    const el = $("at-path-menu");
    if (!el) return;
    if (mode !== "at" || !items.length) {
      el.classList.add("is-hidden");
      return;
    }
    el.classList.remove("is-hidden");
    el.innerHTML =
      `<div class="slash-menu-hdr"><span>Mount workspace file (@path)</span><span class="mono muted-xs">Enter to mount T1</span></div>` +
      items
        .map(
          (p, i) => `
          <button type="button" class="slash-item${i === selectedIdx ? " is-selected" : ""}" data-at-idx="${i}">
            <span class="slash-cmd mono">@${escapeHtml(p)}</span>
            <span class="slash-desc">Mount to KV-as-RAM (T1)</span>
          </button>`,
        )
        .join("");
  }

  function applySelection(idx) {
    const input = $("chat-input");
    if (!input) return;
    const picked = items[idx];
    if (!picked) return;
    if (mode === "slash") {
      if (picked.args) {
        input.value = `${picked.cmd} `;
        hide();
        input.focus();
        onSyncComposerButtons?.();
      } else {
        input.value = "";
        hide();
        onSyncComposerButtons?.();
        onDispatchSlash?.({ cmd: picked.cmd, arg: "", meta: picked });
      }
      return;
    }
    if (mode === "at" && lastAtRange) {
      const before = input.value.slice(0, lastAtRange.startIndex);
      const after = input.value.slice(lastAtRange.endIndex);
      input.value = `${before}${atName(picked)} ${after}`.trimStart();
      hide();
      input.focus();
      onSyncComposerButtons?.();
      onMountAtPath?.(picked);
    }
  }

  function handleInput() {
    const input = $("chat-input");
    if (!input) return;
    const val = input.value || "";
    const trimmed = val.trimStart();
    if (trimmed.startsWith("/") && !trimmed.includes(" ")) {
      const matches = filterSlashCommands(trimmed);
      if (matches.length) {
        mode = "slash";
        items = matches.slice(0, 10);
        selectedIdx = Math.min(selectedIdx, items.length - 1);
        $("at-path-menu")?.classList.add("is-hidden");
        renderSlashMenu();
        return;
      }
    }
    const atInfo = extractAtPathQuery(val, input.selectionStart);
    if (atInfo) {
      const paths = filterWorkspacePaths(state.files || [], atInfo.query);
      if (paths.length) {
        mode = "at";
        items = paths;
        lastAtRange = atInfo;
        selectedIdx = Math.min(selectedIdx, items.length - 1);
        $("slash-menu")?.classList.add("is-hidden");
        renderAtMenu();
        return;
      }
    }
    hide();
  }

  /** Returns true if key event was consumed by open `/` or `@` menu. */
  function handleKeyDown(ev) {
    if (!mode || !items.length) return false;
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      selectedIdx = (selectedIdx + 1) % items.length;
      if (mode === "slash") renderSlashMenu();
      else renderAtMenu();
      return true;
    }
    if (ev.key === "ArrowUp") {
      ev.preventDefault();
      selectedIdx = (selectedIdx - 1 + items.length) % items.length;
      if (mode === "slash") renderSlashMenu();
      else renderAtMenu();
      return true;
    }
    if (ev.key === "Enter" || ev.key === "Tab") {
      ev.preventDefault();
      applySelection(selectedIdx);
      return true;
    }
    if (ev.key === "Escape") {
      ev.preventDefault();
      hide();
      return true;
    }
    return false;
  }

  function wire() {
    $("slash-menu")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-slash-idx]");
      if (btn) applySelection(Number(btn.dataset.slashIdx));
    });
    $("at-path-menu")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-at-idx]");
      if (btn) applySelection(Number(btn.dataset.atIdx));
    });
  }

  return {
    handleInput,
    handleKeyDown,
    hide,
    isOpen: () => Boolean(mode && items.length),
    wire,
  };
}

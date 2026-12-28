/**
 * KVLink Studio Built-in Skin: `chronicler` (Chronicler Manuscript)
 *
 * 3-Projection Book, Novel & Worldbuilding workbench:
 *  - Tab 1 (`binder` / Prose): Split Manuscript Binder + Single Scene Prose Editor |
 *      Scrivenings (per-scene multi-editor scroll + atomic `commit_files` + 409 conflict banner) |
 *      Inline CSP-sandboxed Typeset Preview + Inspector Strip (Frontmatter | Margin Comments)
 *  - Tab 2 (`corkboard` / Cards): Reorderable Index-Card Grid | POV Swimlanes (1-click Mount Thread) +
 *      Two-Orders Toggle (Telling Order | Story Time) + Subtle Status Watermark
 *  - Tab 3 (`outliner` / Table): Sortable Tree-Spreadsheet with folder rollups, Notes dots & KV actions
 *  - Tab 4 (`lore` / Lore & Shield): Layer 1 Spoiler-Shield + Human Knowledge-Horizon Control +
 *      1-Click Blind-Reader Thread + Lore Entity Directory
 *  - Registers WebMCP tools strictly in `book.*`:
 *      book.open_scene, book.highlight_passage, book.toggle_corkboard,
 *      book.reorder_scenes, book.add_margin_comment
 */

import { mountSaveConflict } from "/save_conflict.js";
import { mountUndo } from "/undo_here.js";

const TYPESET_CSP_META =
  `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data: blob:;">`;

const TYPESET_THEME_PALETTES = {
  "sage-light": {
    bg: "#eef5f0",
    pageBg: "#ffffff",
    border: "#cfe0d6",
    text: "#0f231c",
    dim: "#264037",
    muted: "#4b685e",
    accent: "#1d7a5c",
    quoteBg: "rgba(29, 122, 92, 0.08)",
    codeBg: "#e4efe8",
    shadow: "0 8px 28px rgba(15, 35, 28, 0.08)",
  },
  manila: {
    bg: "#f5efe4",
    pageBg: "#fffdf7",
    border: "#dfd2bc",
    text: "#1c1712",
    dim: "#3d3328",
    muted: "#6e6153",
    accent: "#b45309",
    quoteBg: "rgba(180, 83, 9, 0.08)",
    codeBg: "#ede4d3",
    shadow: "0 8px 28px rgba(28, 23, 18, 0.09)",
  },
  "evergreen-dark": {
    bg: "#0b1411",
    pageBg: "#111e19",
    border: "#233a32",
    text: "#ebf5f0",
    dim: "#c5dad1",
    muted: "#8aa89c",
    accent: "#6ee0b4",
    quoteBg: "rgba(110, 224, 180, 0.1)",
    codeBg: "#172822",
    shadow: "0 10px 30px rgba(0, 0, 0, 0.45)",
  },
  midnight: {
    bg: "#0b0e14",
    pageBg: "#111622",
    border: "#242e42",
    text: "#e6edf7",
    dim: "#a9b8d0",
    muted: "#6e809d",
    accent: "#38bdf8",
    quoteBg: "rgba(56, 189, 248, 0.1)",
    codeBg: "#151b28",
    shadow: "0 10px 30px rgba(0, 0, 0, 0.5)",
  },
  "archmage-dark": {
    bg: "#070b18",
    pageBg: "#0e162b",
    border: "#24365e",
    text: "#e6f0fa",
    dim: "#b8c7e0",
    muted: "#8ea6cc",
    accent: "#50a7f2",
    quoteBg: "rgba(167, 242, 235, 0.10)",
    codeBg: "#15213d",
    shadow: "0 12px 34px rgba(0, 0, 0, 0.62)",
  },
};

const MD_EXTS = new Set([".md", ".markdown", ".mdx", ".txt"]);
const VALID_VIEWS = new Set(["binder", "corkboard", "outliner", "typeset", "lore"]);
const SCAN_BATCH_SIZE = 12;

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getCurrentStudioTheme() {
  if (typeof document === "undefined") return "sage-light";
  return document.documentElement?.dataset?.theme || "sage-light";
}

function slugifyId(prefix, text) {
  const clean = String(text || "")
    .replace(/[^a-zA-Z0-9_]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .toLowerCase()
    .slice(0, 40);
  return `${prefix}_${clean || "item"}`;
}

function countWords(text) {
  const matches = String(text || "").match(/\b[\w'’-]+\b/g);
  return matches ? matches.length : 0;
}

function formatReadingTime(words) {
  if (!words) return "0 min read";
  const mins = Math.max(1, Math.round(words / 250));
  return `${mins} min read`;
}

function shortHash(hashStr) {
  const s = String(hashStr || "").trim();
  return s ? s.slice(0, 7) : "—";
}

/**
 * Lightweight YAML frontmatter parser matching `MarkdownProseIndexer.parse_frontmatter`.
 */
function parseFrontmatter(content) {
  const src = String(content || "");
  if (!src.startsWith("---")) {
    return { meta: {}, body: src, hasFrontmatter: false };
  }
  const lines = src.split("\n");
  if (!lines.length || lines[0].trim() !== "---") {
    return { meta: {}, body: src, hasFrontmatter: false };
  }
  let endIdx = -1;
  for (let i = 1; i < lines.length; i++) {
    const t = lines[i].trim();
    if (t === "---" || t === "...") {
      endIdx = i;
      break;
    }
  }
  if (endIdx < 0) {
    return { meta: {}, body: src, hasFrontmatter: false };
  }
  const fmLines = lines.slice(1, endIdx);
  const body = lines.slice(endIdx + 1).join("\n");
  const meta = {};
  let curListKey = null;
  for (const ln of fmLines) {
    const stripped = ln.trim();
    if (!stripped || stripped.startsWith("#")) continue;
    if (stripped.startsWith("- ") && curListKey) {
      if (!Array.isArray(meta[curListKey])) meta[curListKey] = [];
      meta[curListKey].push(stripped.slice(2).trim().replace(/^['"]|['"]$/g, ""));
      continue;
    }
    curListKey = null;
    const colon = stripped.indexOf(":");
    if (colon !== -1) {
      const key = stripped.slice(0, colon).trim().toLowerCase();
      const val = stripped.slice(colon + 1).trim();
      if (!val) {
        meta[key] = [];
        curListKey = key;
      } else if (val.startsWith("[") && val.endsWith("]")) {
        meta[key] = val
          .slice(1, -1)
          .split(",")
          .map((x) => x.trim().replace(/^['"]|['"]$/g, ""))
          .filter(Boolean);
      } else if (val.toLowerCase() === "true" || val.toLowerCase() === "false") {
        meta[key] = val.toLowerCase() === "true";
      } else {
        meta[key] = val.replace(/^['"]|['"]$/g, "");
      }
    }
  }
  return { meta, body, hasFrontmatter: true };
}

/**
 * Cleanly update YAML frontmatter keys without mutating prose body text.
 */
function applyFrontmatterPatch(fullText, patch) {
  const { meta, body } = parseFrontmatter(fullText);
  const merged = { ...meta };
  for (const [k, v] of Object.entries(patch)) {
    if (v === null || v === undefined || v === "" || (Array.isArray(v) && v.length === 0)) {
      delete merged[k];
    } else {
      merged[k] = v;
    }
  }
  const keyOrder = [
    "chapter",
    "order_rank",
    "story_time",
    "act",
    "pov",
    "status",
    "location",
    "characters",
    "depends_on",
    "synopsis",
    "tags",
    "spoiler_locked",
  ];
  const allKeys = [
    ...keyOrder.filter((k) => k in merged),
    ...Object.keys(merged).filter((k) => !keyOrder.includes(k)),
  ];
  if (!allKeys.length) {
    return body.replace(/^\n+/, "");
  }
  const fmOut = ["---"];
  for (const k of allKeys) {
    const val = merged[k];
    if (Array.isArray(val)) {
      fmOut.push(`${k}: [${val.join(", ")}]`);
    } else if (typeof val === "boolean") {
      fmOut.push(`${k}: ${val ? "true" : "false"}`);
    } else {
      const s = String(val).replace(/\r?\n/g, " ").trim();
      const needsQuotes = /[:#[\]{}]/.test(s);
      fmOut.push(`${k}: ${needsQuotes ? JSON.stringify(s) : s}`);
    }
  }
  fmOut.push("---");
  const cleanBody = body.startsWith("\n") ? body : `\n${body}`;
  return `${fmOut.join("\n")}${cleanBody}`;
}

function extractHeadings(body) {
  const out = [];
  for (const ln of String(body || "").split("\n")) {
    const m = ln.trim().match(/^(#{1,6})\s+(.+)$/);
    if (m) out.push({ level: m[1].length, text: m[2].trim(), raw: ln.trim() });
  }
  return out;
}

/**
 * Adaptive Naming: # Heading -> meta.title -> meta.synopsis (48 chars) -> first prose line (48 chars) -> filename.
 */
function computeAdaptiveTitle(meta, headings, body, fileName) {
  if (headings && headings.length && headings[0].text) {
    return headings[0].text.trim();
  }
  if (meta && meta.title && String(meta.title).trim()) {
    return String(meta.title).trim();
  }
  if (meta && meta.synopsis && String(meta.synopsis).trim()) {
    const syn = String(meta.synopsis).trim();
    return syn.length > 48 ? `${syn.slice(0, 47).trim()}…` : syn;
  }
  for (const ln of String(body || "").split("\n")) {
    const t = ln
      .trim()
      .replace(/^[*_>`#\-\s]+/, "")
      .replace(/[*_`[\]]/g, "")
      .trim();
    if (!t || /^[-*_]{3,}$/.test(t)) continue;
    return t.length > 48 ? `${t.slice(0, 47).trim()}…` : t;
  }
  return String(fileName || "Untitled").replace(/\.[^.]+$/, "");
}

function extractExcerpt(body, maxLen = 170) {
  const lines = String(body || "").split("\n");
  const prose = [];
  for (const ln of lines) {
    const t = ln.trim();
    if (!t || t.startsWith("#") || t.startsWith("```") || t.startsWith("|") || /^[-*_]{3,}$/.test(t)) continue;
    const clean = t.replace(/^>\s*/, "").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/[*_`[\]]/g, "").trim();
    if (!clean) continue;
    prose.push(clean);
    if (prose.join(" ").length >= maxLen) break;
  }
  const joined = prose.join(" ");
  if (!joined) return "No synopsis or prose excerpt yet.";
  return joined.length > maxLen ? `${joined.slice(0, maxLen - 1).trim()}…` : joined;
}

function folderOfPath(relPath) {
  const parts = String(relPath || "").split("/");
  if (parts.length <= 1) return "Root";
  return parts.slice(0, -1).join("/");
}

function isSpoilerLockedMeta(meta) {
  if (!meta) return false;
  if (meta.spoiler_locked === true) return true;
  if (Array.isArray(meta.tags) && meta.tags.map((t) => String(t).toLowerCase()).includes("spoiler_locked")) {
    return true;
  }
  return false;
}

/**
 * Parse `story_time` into a sortable tuple (supports numbers, ISO dates, "Day 1 · 21:00", etc.).
 */
function parseStoryTimeSortKey(raw) {
  if (raw === null || raw === undefined) return null;
  const s = String(raw).trim();
  if (!s) return null;
  const num = Number(s);
  if (!Number.isNaN(num) && /^[-+]?\d+(\.\d+)?$/.test(s)) {
    return { kind: 0, nums: [num], str: s.toLowerCase() };
  }
  const nums = (s.match(/\d+(?:\.\d+)?/g) || []).map((n) => Number(n));
  if (nums.length) {
    return { kind: 1, nums, str: s.toLowerCase() };
  }
  return { kind: 2, nums: [], str: s.toLowerCase() };
}

function compareStoryTime(aVal, bVal) {
  const ka = parseStoryTimeSortKey(aVal);
  const kb = parseStoryTimeSortKey(bVal);
  if (!ka && !kb) return 0;
  if (ka && !kb) return -1;
  if (!ka && kb) return 1;
  if (ka.kind === 0 && kb.kind === 0) return ka.nums[0] - kb.nums[0];
  const len = Math.max(ka.nums.length, kb.nums.length);
  for (let i = 0; i < len; i++) {
    const na = i < ka.nums.length ? ka.nums[i] : 0;
    const nb = i < kb.nums.length ? kb.nums[i] : 0;
    if (na !== nb) return na - nb;
  }
  return ka.str.localeCompare(kb.str);
}

/**
 * Render active Markdown scene into crisp serif book typography inside CSP-sandboxed iframe.
 */
function renderTypesetHtml(rawMarkdown, filePath, { theme = getCurrentStudioTheme(), fontSize = 16.5, dropCap = true } = {}) {
  const pal = TYPESET_THEME_PALETTES[theme] || TYPESET_THEME_PALETTES["sage-light"];
  const { meta, body } = parseFrontmatter(rawMarkdown);
  const words = countWords(body);
  const pages = Math.max(1, Math.ceil(words / 275));
  const readMin = formatReadingTime(words);

  const inlineFmt = (txt) => {
    const fmtSpan = (s) =>
      escHtml(s)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>")
        .replace(/--/g, "—");
    // Parse Markdown links `[label](url)` first so backticks inside link text render cleanly
    const parts = [];
    const linkRe = /\[([^\]]+)\]\(([^)\s]+)\)/g;
    let last = 0;
    let m;
    while ((m = linkRe.exec(String(txt || ""))) !== null) {
      if (m.index > last) parts.push(fmtSpan(txt.slice(last, m.index)));
      const labelHtml = fmtSpan(m[1]);
      const rawUrl = m[2];
      const safeHref = /^https?:\/\//i.test(rawUrl) ? escHtml(rawUrl) : "";
      if (safeHref) {
        parts.push(`<a href="${safeHref}" target="_blank" rel="noopener noreferrer" style="color:${pal.accent};text-decoration:underline;">${labelHtml}</a>`);
      } else {
        parts.push(`<span style="color:${pal.accent};text-decoration:underline;text-underline-offset:2px;" title="${escHtml(rawUrl)}">${labelHtml}</span>`);
      }
      last = m.index + m[0].length;
    }
    if (last < String(txt || "").length) parts.push(fmtSpan(String(txt || "").slice(last)));
    return parts.join("");
  };

  const lines = String(body || "").split("\n");
  const htmlParts = [];
  let inCode = false;
  let inList = false;
  let firstProseSeen = false;
  let prevWasPara = false;
  let chapterHeading = meta.chapter ? `Chapter ${meta.chapter}` : "";

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const trimmed = raw.trim();
    if (trimmed.startsWith("```")) {
      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }
      htmlParts.push(inCode ? "</code></pre>" : "<pre><code>");
      inCode = !inCode;
      prevWasPara = false;
      continue;
    }
    if (inCode) {
      htmlParts.push(escHtml(raw) + "\n");
      continue;
    }
    if (!trimmed) {
      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }
      continue;
    }
    if (/^([-*_])\1{2,}$/.test(trimmed)) {
      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }
      htmlParts.push(`<div class="scene-break" aria-label="Scene break">⁂</div>`);
      prevWasPara = false;
      continue;
    }
    const h = trimmed.match(/^(#{1,6})\s+(.*)$/);
    if (h) {
      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }
      const lvl = h[1].length;
      if (lvl === 1 && !chapterHeading) chapterHeading = h[2].trim();
      htmlParts.push(`<h${lvl}>${inlineFmt(h[2])}</h${lvl}>`);
      prevWasPara = false;
      continue;
    }
    const bq = trimmed.match(/^>\s?(.*)$/);
    if (bq) {
      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }
      htmlParts.push(`<blockquote>${inlineFmt(bq[1])}</blockquote>`);
      prevWasPara = false;
      continue;
    }
    const li = trimmed.match(/^[-*]\s+(.*)$/);
    if (li) {
      if (!inList) {
        htmlParts.push("<ul>");
        inList = true;
      }
      htmlParts.push(`<li>${inlineFmt(li[1])}</li>`);
      prevWasPara = false;
      continue;
    }
    if (inList) {
      htmlParts.push("</ul>");
      inList = false;
    }
    const cls = [];
    if (!firstProseSeen && dropCap) {
      cls.push("lead-para");
      firstProseSeen = true;
    } else if (prevWasPara) {
      cls.push("indent-para");
    } else {
      firstProseSeen = true;
    }
    htmlParts.push(`<p${cls.length ? ` class="${cls.join(" ")}"` : ""}>${inlineFmt(trimmed)}</p>`);
    prevWasPara = true;
  }
  if (inList) htmlParts.push("</ul>");
  if (inCode) htmlParts.push("</code></pre>");

  const metaBits = [];
  if (meta.pov) metaBits.push(`POV: ${escHtml(meta.pov)}`);
  if (meta.story_time !== undefined && meta.story_time !== "") metaBits.push(`🕒 ${escHtml(meta.story_time)}`);
  if (meta.location) metaBits.push(escHtml(meta.location));
  if (meta.status) metaBits.push(String(meta.status).toUpperCase());

  const headerHtml = `
    <header class="running-head">
      <span>${escHtml(chapterHeading || filePath || "Manuscript Draft")}</span>
      <span>${metaBits.join(" · ") || "Chronicler Typeset"}</span>
    </header>
  `;

  const bodyHtml = htmlParts.length
    ? htmlParts.join("\n")
    : `<p class="empty-note">Open a Markdown chapter or scene to preview its typeset book layout.</p>`;

  return `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
${TYPESET_CSP_META}
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: ${pal.bg};
    color: ${pal.text};
    font-family: "Charter", "Iowan Old Style", "Palatino Linotype", Georgia, serif;
  }
  .book-wrap {
    padding: 16px 14px 32px;
    display: flex;
    justify-content: center;
  }
  .book-page {
    width: 100%;
    max-width: 680px;
    min-height: 82vh;
    background: ${pal.pageBg};
    border: 1px solid ${pal.border};
    border-radius: 6px;
    box-shadow: ${pal.shadow};
    padding: clamp(20px, 4vw, 36px) clamp(18px, 5vw, 48px) 36px;
    display: flex;
    flex-direction: column;
  }
  .running-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 10.5px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: ${pal.muted};
    border-bottom: 1px solid ${pal.border};
    padding-bottom: 8px;
    margin-bottom: 26px;
    gap: 12px;
  }
  .book-body {
    flex: 1;
    font-size: ${Number(fontSize)}px;
    line-height: 1.78;
  }
  h1 {
    font-size: 1.85em;
    font-weight: 700;
    text-align: center;
    margin: 6px 0 22px;
    color: ${pal.text};
    letter-spacing: 0.01em;
  }
  h2 {
    font-size: 1.25em;
    font-weight: 600;
    margin: 24px 0 12px;
    color: ${pal.accent};
    border-bottom: 1px solid ${pal.border};
    padding-bottom: 4px;
  }
  h3 {
    font-size: 1.08em;
    font-weight: 600;
    margin: 18px 0 8px;
    color: ${pal.dim};
  }
  p {
    margin: 0 0 0.72em;
    text-align: justify;
    hyphens: auto;
  }
  p.indent-para {
    text-indent: 1.65em;
    margin-top: -0.35em;
  }
  p.lead-para::first-letter {
    float: left;
    font-size: 3.1em;
    line-height: 0.86;
    padding: 4px 8px 0 0;
    color: ${pal.accent};
    font-weight: 700;
  }
  .scene-break {
    text-align: center;
    color: ${pal.accent};
    font-size: 1.3em;
    letter-spacing: 0.4em;
    margin: 22px 0;
    user-select: none;
  }
  blockquote {
    margin: 14px 12px;
    padding: 10px 16px;
    border-left: 3px solid ${pal.accent};
    background: ${pal.quoteBg};
    color: ${pal.dim};
    font-style: italic;
    border-radius: 0 5px 5px 0;
  }
  pre {
    background: ${pal.codeBg};
    border: 1px solid ${pal.border};
    border-radius: 6px;
    padding: 10px 12px;
    overflow-x: auto;
    font-family: ui-monospace, Menlo, monospace;
    font-size: 0.82em;
  }
  code {
    background: ${pal.codeBg};
    padding: 1px 4px;
    border-radius: 3px;
    font-family: ui-monospace, Menlo, monospace;
    font-size: 0.85em;
  }
  pre code { background: transparent; padding: 0; }
  ul { padding-left: 1.5em; margin: 10px 0 14px; }
  li { margin-bottom: 4px; }
  .empty-note { color: ${pal.muted}; text-align: center; font-style: italic; margin-top: 40px; }
  .book-footer {
    margin-top: 32px;
    padding-top: 10px;
    border-top: 1px solid ${pal.border};
    display: flex;
    justify-content: space-between;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 11px;
    color: ${pal.muted};
  }
</style>
</head>
<body>
  <div class="book-wrap">
    <article class="book-page">
      ${headerHtml}
      <div class="book-body">${bodyHtml}</div>
      <footer class="book-footer">
        <span>${words.toLocaleString()} words · ${escHtml(readMin)}</span>
        <span>≈ ${pages} book ${pages === 1 ? "page" : "pages"}</span>
      </footer>
    </article>
  </div>
</body>
</html>`;
}

export async function mount(sdk, container, ctx) {
  let activeTab = VALID_VIEWS.has(ctx?.activeTabId) ? ctx.activeTabId : "binder";
  let proseMode = activeTab === "typeset" ? "typeset" : "single"; // "single" | "scrivenings" | "typeset"
  if (activeTab === "typeset") activeTab = "binder";

  let binderCollapsed = false;
  let inspectorCollapsed = false;
  let inspectorTab = "frontmatter"; // "frontmatter" | "comments"
  let useSansFont = false;
  let typesetFontSize = 16.5;
  let typesetDropCap = true;
  let binderFilter = "";

  // Cards (Corkboard) state
  let corkboardGroup = "__all__";
  let corkboardMode = "grid"; // "grid" | "swimlanes"
  let corkboardOrder = "telling"; // "telling" | "story_time"

  // Scrivenings state
  let scriveningsGroup = "__all__";
  const scriveningsState = new Map(); // path -> { path, title, meta, content, originalContent, contentHash, revision, conflict }

  // Outliner Table state
  let outlinerFilter = "";
  let outlinerSortKey = "order"; // "order" | "title" | "pov" | "story_time" | "status" | "words" | "tier"
  let outlinerSortDir = "asc"; // "asc" | "desc"
  let outlinerGroupByFolder = true;

  // Lore & Comments state
  let loreFilter = "all"; // "all" | "character" | "location" | "scene"
  let loreMemQuery = "";
  let loreMemHorizonSafe = true;
  let loreMemResult = null;
  let loreMemLoading = false;
  let loreMemError = null;
  let currentScene = null; // { path, content, originalContent, contentHash, revision, mode, brick_id, kv_tier }
  let currentSceneComments = [];
  let commentCountsByPath = new Map(); // path -> { total, open }
  let highlightInfo = null; // { startLine, endLine, label }
  let manuscriptDocs = [];
  let workspaceScannedOnce = false;
  let docMetaCache = new Map(); // path -> { size_bytes, parsed }
  let guardrailsData = null;
  let dragCardId = null;

  container.innerHTML = `
    <div class="scriv-root">
      <!-- Tab 1: Prose (Single Scene | Scrivenings | Inline Typeset + Frontmatter & Margin Comments) -->
      <div class="scriv-panel ${activeTab === "binder" ? "active" : ""}" data-scriv-panel="binder">
        <div class="scriv-toolbar" data-fold-bar="Scene tools">
          <div class="scriv-toolbar-left">
            <button id="scriv-btn-toggle-binder" class="btn btn-xs" title="Toggle Manuscript Binder"><span>☰<span class="scriv-binder-word"> Binder</span></span></button>
            <div class="scriv-seg-group" role="tablist" aria-label="Prose Mode" data-fold>
              <button class="scriv-seg-btn ${proseMode === "single" ? "active" : ""}" data-prose-mode="single" title="Edit active scene">Single Scene</button>
              <button class="scriv-seg-btn ${proseMode === "scrivenings" ? "active" : ""}" data-prose-mode="scrivenings" title="Multi-scene Scrivenings scroll with atomic commit">Scrivenings</button>
              <button class="scriv-seg-btn ${proseMode === "typeset" ? "active" : ""}" data-prose-mode="typeset" title="CSP-sandboxed serif book preview">✒ Typeset</button>
            </div>
            <span id="scriv-doc-title" class="scriv-doc-title">Manuscript Workbench</span>
            <span data-fold id="scriv-doc-tier" class="scriv-tier-badge">unmounted</span>
            <span id="scriv-doc-spoiler" class="scriv-pill scriv-pill-spoiler scriv-hidden">🛡️ Spoiler-Shield</span>
          </div>
          <div class="scriv-toolbar-right">
            <button data-fold id="scriv-btn-book-lens" class="btn btn-xs" title="Create or activate spoiler-safe Book Manuscript lens">✨ Create Book Lens</button>
            <button data-fold id="scriv-btn-font" class="btn btn-xs" title="Toggle Serif / Sans prose font">Aa Serif</button>
            <button data-fold id="scriv-btn-mount-lore" class="btn btn-xs" title="Mount linked character & location lore as T1">🧭 Mount Linked Lore</button>
            <button data-fold id="scriv-btn-hot-t2" class="btn btn-xs btn-emerald" title="Promote active scene to Hot T2">🔥 Hot T2</button>
            <button data-fold id="scriv-btn-split" class="btn btn-xs" title="Split scene at cursor (Ctrl+Alt+K) — select text to use as Part 2 title">✂ Split</button>
            <button data-fold id="scriv-btn-look" class="btn btn-xs" title="The local model reads this scene again, notes at most three weak places and writes a second version. Yours stays, and you choose. Tried out with creative texts that had a task.">Look at it again</button>
            <button data-fold id="scriv-btn-excise" class="btn btn-xs btn-danger" title="Excise selected text from GPU KV">✂ Excise Selection</button>
            <button id="scriv-btn-undo" class="btn btn-xs" aria-label="Undo" disabled>↶<span class="scriv-wide-only"> Undo</span></button>
            <button id="scriv-btn-redo" class="btn btn-xs" title="Redo (Ctrl+Shift+Z)" aria-label="Redo" hidden>↷</button>
            <button id="scriv-btn-save" class="btn btn-xs btn-accent" title="Save + Patch Hot T2 (Ctrl+S)">💾 Save</button>
          </div>
        </div>

        <div id="scriv-manuscript-grid" class="scriv-manuscript-grid">
          <aside class="scriv-binder-rail">
            <div class="scriv-binder-top">
              <input id="scriv-binder-search" class="scriv-binder-search" placeholder="Filter scenes, POV…" />
              <button id="scriv-btn-rescan" class="btn btn-xs" title="Rescan manuscript Markdown files">↻</button>
            </div>
            <div id="scriv-binder-list" class="scriv-binder-list"></div>
          </aside>

          <section class="scriv-editor-col">
            <div id="scriv-highlight-banner" class="scriv-highlight-banner hidden">
              <span id="scriv-highlight-text"></span>
              <button id="scriv-highlight-dismiss" class="btn btn-xs">✕</button>
            </div>

            <div id="scriv-save-conflict" class="scriv-save-conflict" role="alert" hidden></div>
            <div id="scriv-look" class="scriv-look" hidden></div>

            <!-- Single-Scene Empty State -->
            <div id="scriv-empty-wrap" class="scriv-empty-wrap"></div>

            <!-- Single-Scene Editor -->
            <div id="scriv-prose-stage" class="scriv-prose-stage scriv-hidden">
              <textarea id="scriv-prose-textarea" class="scriv-prose-textarea" spellcheck="true" placeholder="Write your scene in Markdown…"></textarea>
            </div>

            <!-- Scrivenings Multi-Scene Stage -->
            <div id="scriv-scrivenings-stage" class="scriv-scrivenings-stage scriv-hidden">
              <div class="scriv-subbar">
                <div class="scriv-toolbar-left">
                  <span class="scriv-doc-path scriv-wide-only">Scrivenings Group:</span>
                  <select id="scriv-scriv-group" class="select-compact"></select>
                  <span id="scriv-scriv-dirty-pill" class="scriv-pill">0 unsaved</span>
                </div>
                <div class="scriv-toolbar-right">
                  <button id="scriv-scriv-reload" class="btn btn-xs" title="Reload all scenes from disk"><span>↻<span class="scriv-wide-only"> Reload</span></span></button>
                  <button id="scriv-scriv-save-all" class="btn btn-xs btn-accent" title="Atomic multi-file commit (Ctrl+S)"><span>💾 Save All<span class="scriv-wide-only"> (Ctrl+S)</span></span></button>
                </div>
              </div>
              <div id="scriv-scrivenings-scroll" class="scriv-scrivenings-scroll"></div>
            </div>

            <!-- Inline CSP-Sandboxed Typeset Preview Stage -->
            <div id="scriv-typeset-stage" class="scriv-typeset-stage scriv-hidden">
              <div class="scriv-subbar">
                <div class="scriv-toolbar-left">
                  <span id="scriv-typeset-title" class="scriv-doc-title scriv-wide-only">✒ Typeset Book Preview</span>
                  <span id="scriv-typeset-meta" class="scriv-pill scriv-wide-only">0 words</span>
                  <span class="badge badge-emerald scriv-wide-only">CSP Sandboxed</span>
                </div>
                <div class="scriv-toolbar-right">
                  <select id="scriv-typeset-size" class="select-compact" title="Book font size">
                    <option value="14.5">Compact (14.5px)</option>
                    <option value="16.5" selected>Book (16.5px)</option>
                    <option value="19">Large Print (19px)</option>
                  </select>
                  <button id="scriv-typeset-dropcap" class="btn btn-xs btn-accent" title="Toggle chapter drop-cap">Drop-Cap: On</button>
                  <button id="scriv-typeset-sync" class="btn btn-xs">↻ Sync</button>
                </div>
              </div>
              <iframe id="scriv-typeset-frame" class="scriv-typeset-frame" title="Manuscript typeset preview" sandbox="allow-scripts"></iframe>
            </div>

            <!-- Inspector Strip (Frontmatter | Margin Comments) -->
            <div id="scriv-inspector-strip" class="scriv-inspector-strip scriv-hidden">
              <div class="scriv-inspector-hdr">
                <div class="scriv-insp-tabs">
                  <button class="scriv-insp-tab active" data-insp-tab="frontmatter">YAML Frontmatter</button>
                  <button class="scriv-insp-tab" data-insp-tab="comments">
                    💬 Margin Comments
                    <span id="scriv-cmt-badge" class="scriv-presence-dot empty">0</span>
                  </button>
                </div>
                <div class="scriv-card-actions-group">
                  <button id="scriv-btn-apply-fm" class="btn btn-xs btn-accent" title="Update YAML frontmatter without altering body prose">Apply Frontmatter</button>
                  <button id="scriv-btn-toggle-inspector" class="btn btn-xs">▾</button>
                </div>
              </div>

              <!-- Frontmatter Sub-pane -->
              <div id="scriv-insp-fm-pane">
                <div class="scriv-fm-grid">
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-chapter">Chapter / Act</label>
                    <input id="scriv-fm-chapter" class="scriv-fm-input" placeholder="e.g. 1" />
                  </div>
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-order-rank">Rank</label>
                    <input id="scriv-fm-order-rank" class="scriv-fm-input" type="number" step="1" placeholder="e.g. 1" />
                  </div>
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-story-time">Story Time</label>
                    <input id="scriv-fm-story-time" class="scriv-fm-input" placeholder="e.g. Day 1 · 21:00 or 10" />
                  </div>
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-pov">POV</label>
                    <input id="scriv-fm-pov" class="scriv-fm-input" placeholder="e.g. Elena" />
                  </div>
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-status">Status</label>
                    <select id="scriv-fm-status" class="scriv-fm-input">
                      <option value="">(unset)</option>
                      <option value="draft">draft</option>
                      <option value="revised">revised</option>
                      <option value="final">final</option>
                    </select>
                  </div>
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-location">Location</label>
                    <input id="scriv-fm-location" class="scriv-fm-input" placeholder="e.g. Old Harbor" />
                  </div>
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-characters">Characters</label>
                    <input id="scriv-fm-characters" class="scriv-fm-input" placeholder="Elena, Marcus" />
                  </div>
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-depends-on">Depends On</label>
                    <input id="scriv-fm-depends-on" class="scriv-fm-input" placeholder="e.g. chapters/ch02_foundry.md" />
                  </div>
                  <div class="scriv-fm-field">
                    <label for="scriv-fm-spoiler">Spoiler Shield</label>
                    <select id="scriv-fm-spoiler" class="scriv-fm-input">
                      <option value="false">Visible to Agent</option>
                      <option value="true">🛡️ spoiler_locked</option>
                    </select>
                  </div>
                </div>
                <div class="scriv-fm-synopsis-row" style="margin-top:6px;">
                  <input id="scriv-fm-synopsis" class="scriv-fm-input" style="flex:1;" placeholder="One-line scene synopsis for Cards & Table…" />
                </div>
                <div id="scriv-linked-lore-row" class="scriv-linked-lore-row" style="margin-top:6px;"></div>
              </div>

              <!-- Margin Comments Sub-pane -->
              <div id="scriv-insp-cmt-pane" class="scriv-comments-pane scriv-hidden">
                <div class="scriv-comment-form">
                  <select id="scriv-cmt-category" class="scriv-fm-input">
                    <option value="author">author</option>
                    <option value="continuity">continuity</option>
                    <option value="voice">voice</option>
                    <option value="pacing">pacing</option>
                    <option value="spoiler">spoiler</option>
                  </select>
                  <span id="scriv-cmt-range-pill" class="scriv-pill">Scene Note</span>
                  <input id="scriv-cmt-input" class="scriv-fm-input" style="flex:1;min-width:180px;" placeholder="Add a sidecar margin note (prose stays clean)…" />
                  <button id="scriv-cmt-add-btn" class="btn btn-xs btn-accent">+ Add Margin Note</button>
                </div>
                <div id="scriv-cmt-list" class="scriv-comment-list"></div>
              </div>
            </div>

            <div class="scriv-statusbar">
              <span id="scriv-status-left">Ready</span>
              <span id="scriv-status-right">0 words · 0 min read</span>
            </div>
          </section>
        </div>
      </div>

      <!-- Tab 2: Cards (Linear Grid | POV Swimlanes + Telling Order | Story Time) -->
      <div class="scriv-panel ${activeTab === "corkboard" ? "active" : ""}" data-scriv-panel="corkboard">
        <div class="scriv-toolbar" data-fold-bar="Card tools">
          <div class="scriv-toolbar-left">
            <span class="scriv-doc-title scriv-wide-only">🗂 Scene Cards</span>
            <select id="scriv-cork-group" class="select-compact"></select>
            <div class="scriv-seg-group" aria-label="Cards Layout" data-fold>
              <button class="scriv-seg-btn active" data-cork-mode="grid">Linear Grid</button>
              <button class="scriv-seg-btn" data-cork-mode="swimlanes">POV Swimlanes</button>
            </div>
            <div class="scriv-seg-group" aria-label="Scene Order" data-fold>
              <button class="scriv-seg-btn active" data-cork-order="telling">Telling Order</button>
              <button class="scriv-seg-btn" data-cork-order="story_time">🕒 Story Time</button>
            </div>
            <span id="scriv-cork-stats" class="scriv-pill">0 scenes</span>
            <span id="scriv-cork-lint" class="scriv-pill scriv-pill-warn scriv-hidden"></span>
          </div>
          <div class="scriv-toolbar-right">
            <span data-fold id="scriv-cork-hint" class="scriv-doc-path">Drag cards or use ← / → to reorder</span>
            <button data-fold id="scriv-cork-refresh" class="btn btn-xs">↻ Refresh</button>
          </div>
        </div>
        <div class="scriv-scroll-pane">
          <div id="scriv-corkboard-host"></div>
        </div>
      </div>

      <!-- Tab 3: Table (Sortable Outliner Tree-Spreadsheet) -->
      <div class="scriv-panel ${activeTab === "outliner" ? "active" : ""}" data-scriv-panel="outliner">
        <div class="scriv-toolbar" data-fold-bar="Table tools">
          <div class="scriv-toolbar-left">
            <span class="scriv-doc-title scriv-wide-only">📊 Manuscript Outliner</span>
            <input id="scriv-outliner-search" class="scriv-binder-search" style="width:210px;" placeholder="Search title, POV, status, path…" />
            <select data-fold id="scriv-outliner-sort" class="select-compact" title="Sort column">
              <option value="order">Sort: Order</option>
              <option value="title">Sort: Title</option>
              <option value="pov">Sort: POV</option>
              <option value="story_time">Sort: Story Time</option>
              <option value="status">Sort: Status</option>
              <option value="words">Sort: Words</option>
              <option value="tier">Sort: KV Tier</option>
            </select>
            <button data-fold id="scriv-outliner-dir" class="btn btn-xs" title="Toggle ascending / descending">↑ Asc</button>
            <button data-fold id="scriv-outliner-group-toggle" class="btn btn-xs btn-accent" title="Group rows by folder with rollups">📁 Grouped</button>
          </div>
          <div class="scriv-toolbar-right">
            <span id="scriv-outliner-lint" class="scriv-pill scriv-pill-warn scriv-hidden"></span>
            <span data-fold id="scriv-outliner-stats" class="scriv-pill">0 scenes</span>
            <button id="scriv-checks-run" class="btn btn-xs scriv-hidden" title="Run the checks of this project">Checks</button>
            <button data-fold id="scriv-outliner-refresh" class="btn btn-xs">↻ Refresh</button>
          </div>
        </div>
        <div class="scriv-scroll-pane">
          <div id="scriv-checks-host"></div>
          <div id="scriv-outliner-host" class="scriv-outliner-wrap"></div>
        </div>
      </div>

      <!-- Tab 4: Lore & Spoiler Shield + Human Knowledge-Horizon Control -->
      <div class="scriv-panel ${activeTab === "lore" ? "active" : ""}" data-scriv-panel="lore">
        <div class="scriv-toolbar">
          <div class="scriv-toolbar-left">
            <span class="scriv-doc-title">🧭 Worldbuilding Lore &amp; Spoiler Shield</span>
          </div>
          <div class="scriv-toolbar-right">
            <button id="scriv-lore-refresh" class="btn btn-xs">↻ Rescan</button>
          </div>
        </div>
        <div class="scriv-scroll-pane">
          <div id="scriv-shield-host"></div>
          <div id="scriv-lore-mem-host"></div>
          <div class="scriv-lore-filter-bar">
            <div class="scriv-card-actions-group">
              <button class="btn btn-xs btn-accent scriv-lore-filter" data-lore-filter="all">All Entities</button>
              <button class="btn btn-xs scriv-lore-filter" data-lore-filter="character">Characters</button>
              <button class="btn btn-xs scriv-lore-filter" data-lore-filter="location">Locations</button>
              <button class="btn btn-xs scriv-lore-filter" data-lore-filter="scene">Scenes &amp; Arcs</button>
            </div>
            <span id="scriv-lore-count" class="scriv-doc-path"></span>
          </div>
          <div id="scriv-lore-grid" class="scriv-lore-grid"></div>
        </div>
      </div>
    </div>
  `;

  const textarea = container.querySelector("#scriv-prose-textarea");
  const statusLeft = container.querySelector("#scriv-status-left");
  const statusRight = container.querySelector("#scriv-status-right");
  const typesetFrame = container.querySelector("#scriv-typeset-frame");
  const saveConflict = mountSaveConflict({
    host: container.querySelector("#scriv-save-conflict"), textarea, open: (path) => openScene(path, { fromDisk: true }), save: (how) => saveCurrentScene(how),
    file: () => currentScene, changed: (paths) => { sdk.ui.emitLocal("unsaved_files", { paths }); renderBinderList(); },
  });

  function setStatus(msg) {
    if (statusLeft) statusLeft.textContent = msg;
  }

  const undoHere = mountUndo({
    textarea, undoButton: container.querySelector("#scriv-btn-undo"), redoButton: container.querySelector("#scriv-btn-redo"),
    file: () => currentScene, settled: () => saving, lastStep: sdk.files.lastStep, takeBack: sdk.files.takeBack,
    open: openScene, say: setStatus, tell: (message) => sdk.ui.emitLocal("toast", { message }),
  });

  function findBrickForPath(st, relPath) {
    if (!st || !relPath) return null;
    const active = (st.activeBricks || []).find((b) => b.file === relPath);
    if (active) return active;
    const vault = (st.vaultBricks || []).find((b) => b.file === relPath);
    return vault || null;
  }

  function findEntityForPath(st, relPath) {
    if (!st || !relPath) return null;
    const uri = `file://${relPath}`;
    for (const ent of Object.values(st.entities || {})) {
      if (ent.uri === uri || ent.meta?.path === relPath) return ent;
    }
    return null;
  }

  function getOrderedChildrenFromState(st, parentId) {
    const edges = (st?.edges || []).filter((e) => e.from === parentId && e.rel === "contains");
    edges.sort((a, b) => {
      const ao = a.order === undefined || a.order === null ? 999999 : Number(a.order);
      const bo = b.order === undefined || b.order === null ? 999999 : Number(b.order);
      if (ao !== bo) return ao - bo;
      return String(a.to).localeCompare(String(b.to));
    });
    return edges.map((e) => e.to);
  }

  function currentParentIdForGroup(groupName) {
    if (!groupName || groupName === "__all__") return "manuscript_root";
    if (groupName.startsWith("entity:")) return groupName.slice("entity:".length);
    return `folder:${groupName}`;
  }

  function sortDocsByContainsOrder(docs, st, parentId) {
    const orderedIds = getOrderedChildrenFromState(st, parentId);
    const rank = new Map();
    orderedIds.forEach((id, idx) => rank.set(id, idx));
    return [...docs].sort((a, b) => {
      const ra = rank.has(a.entityId) ? rank.get(a.entityId) : (rank.has(a.path) ? rank.get(a.path) : 999999);
      const rb = rank.has(b.entityId) ? rank.get(b.entityId) : (rank.has(b.path) ? rank.get(b.path) : 999999);
      if (ra !== rb) return ra - rb;
      const ora = Number(a.meta?.order_rank);
      const orb = Number(b.meta?.order_rank);
      if (!Number.isNaN(ora) && !Number.isNaN(orb) && ora !== orb) return ora - orb;
      const ca = Number(a.meta?.chapter);
      const cb = Number(b.meta?.chapter);
      if (!Number.isNaN(ca) && !Number.isNaN(cb) && ca !== cb) return ca - cb;
      return a.path.localeCompare(b.path);
    });
  }

  function sortDocsByOrderMode(docs, st, parentId, mode) {
    const telling = sortDocsByContainsOrder(docs, st, parentId);
    if (mode !== "story_time") return telling;
    const tellingIdx = new Map();
    telling.forEach((d, idx) => tellingIdx.set(d.path, idx));
    return [...telling].sort((a, b) => {
      const cmp = compareStoryTime(a.meta?.story_time, b.meta?.story_time);
      if (cmp !== 0) return cmp;
      return (tellingIdx.get(a.path) ?? 0) - (tellingIdx.get(b.path) ?? 0);
    });
  }

  function updateBookLensButton(st) {
    const btn = container.querySelector("#scriv-btn-book-lens");
    if (!btn) return;
    const lenses = st?.lenses || [];
    const hasBookLens = lenses.some((l) => l.id === "book_manuscript");
    const isActive = st?.activeLens?.id === "book_manuscript";
    if (isActive) {
      btn.textContent = "📖 Book Lens Active";
      btn.className = "btn btn-xs btn-emerald";
    } else if (hasBookLens) {
      btn.textContent = "✨ Activate Book Lens";
      btn.className = "btn btn-xs btn-accent";
    } else {
      btn.textContent = "✨ Create Book Lens";
      btn.className = "btn btn-xs btn-accent";
    }
  }

  async function ensureAndActivateBookLens() {
    const st = sdk.getState();
    const exists = (st?.lenses || []).some((l) => l.id === "book_manuscript");
    if (!exists) {
      await sdk.lenses.save({
        id: "book_manuscript",
        name: "Book Manuscript (Spoiler-Safe)",
        recommended_skin: "chronicler",
        anchor_ids: [],
        mounted_ids: (st?.activeBricks || []).filter((b) => b.tier === "T1").map((b) => b.id),
        hot_id: (st?.activeBricks || []).find((b) => b.tier === "T2")?.id || null,
        auto_mount_neighbors: {
          enabled: true,
          rels: ["appears_in", "located_in", "set_in", "contains"],
          max_hops: 1,
          token_budget: 24576,
        },
        extra_deny_tags: ["spoiler_locked"],
      });
    }
    await sdk.lenses.activate("book_manuscript");
    await sdk.refreshState();
    setStatus("Activated Book Manuscript (Spoiler-Safe) lens");
  }

  // -------------------------------------------------------------------------
  // Workspace Scanning (No 50-File Cap — Parallel Batches of 12) + Comments
  // -------------------------------------------------------------------------

  async function refreshAllCommentCounts() {
    try {
      const res = await sdk.comments.list(null, { includeResolved: true });
      const items = Array.isArray(res?.comments) ? res.comments : [];
      const next = new Map();
      for (const c of items) {
        const p = c.path;
        if (!p) continue;
        const cur = next.get(p) || { total: 0, open: 0 };
        cur.total += 1;
        if (!c.resolved) cur.open += 1;
        next.set(p, cur);
      }
      commentCountsByPath = next;
    } catch {
      // Sidecar comments optional if server unavailable
    }
  }

  async function scanManuscriptWorkspace(force = false) {
    try {
      const [listing] = await Promise.all([
        sdk.files.list(""),
        refreshAllCommentCounts(),
      ]);
      const allFiles = listing.files || [];
      const mdFiles = allFiles.filter((f) => MD_EXTS.has(String(f.ext || "").toLowerCase()));
      const st = sdk.getState();

      const priorityScore = (p) => {
        const low = p.toLowerCase();
        if (/^(chapters|scenes|manuscript|book|drafts)\//.test(low)) return 0;
        if (/^(lore|characters|locations|world|notes)\//.test(low)) return 1;
        if (/^docs\//.test(low)) return 2;
        return 3;
      };
      mdFiles.sort((a, b) => priorityScore(a.path) - priorityScore(b.path) || a.path.localeCompare(b.path));

      const docs = [];
      for (let i = 0; i < mdFiles.length; i += SCAN_BATCH_SIZE) {
        const batch = mdFiles.slice(i, i + SCAN_BATCH_SIZE);
        const batchDocs = await Promise.all(
          batch.map(async (f) => {
            const cached = !force ? docMetaCache.get(f.path) : null;
            let parsed = null;
            if (cached && cached.size_bytes === f.size_bytes) {
              parsed = cached.parsed;
            } else {
              try {
                const data = await sdk.files.read(f.path);
                const { meta, body } = parseFrontmatter(data.content || "");
                const headings = extractHeadings(body);
                const wordCount = countWords(body);
                parsed = {
                  meta,
                  headings,
                  wordCount,
                  contentHash: data.content_hash || "",
                  excerpt: meta.synopsis ? String(meta.synopsis) : extractExcerpt(body),
                  title: computeAdaptiveTitle(meta, headings, body, f.name),
                  spoilerLocked: isSpoilerLockedMeta(meta),
                };
                docMetaCache.set(f.path, { size_bytes: f.size_bytes, parsed });
              } catch {
                parsed = {
                  meta: {},
                  headings: [],
                  wordCount: 0,
                  contentHash: "",
                  excerpt: "",
                  title: f.name.replace(/\.[^.]+$/, ""),
                  spoilerLocked: false,
                };
              }
            }
            const ent = findEntityForPath(st, f.path);
            const entityId = ent?.id || `path:${f.path}`; // until the graph has it. Two long paths can have the same number
            const spoilerLocked =
              parsed.spoilerLocked ||
              (Array.isArray(ent?.tags) && ent.tags.includes("spoiler_locked"));
            return {
              path: f.path,
              name: f.name,
              folder: folderOfPath(f.path),
              size_bytes: f.size_bytes,
              mode: f.mode,
              hidden: f.hidden || "",
              entityId,
              ...parsed,
              spoilerLocked,
            };
          })
        );
        docs.push(...batchDocs);
      }

      manuscriptDocs = docs;
      workspaceScannedOnce = true;
      renderBinderList();
      updateProseStageVisibility();
      if (proseMode === "scrivenings" && activeTab === "binder") {
        await loadScriveningsGroup({ preserveDirty: true });
      }
      if (activeTab === "corkboard") renderCorkboard();
      if (activeTab === "outliner") renderOutliner();
      if (activeTab === "lore") renderLoreTab();
    } catch (err) {
      workspaceScannedOnce = true;
      setStatus(`Workspace scan error: ${err.message}`);
    }
  }

  // -------------------------------------------------------------------------
  // Prose Mode Switching (Single Scene | Scrivenings | Typeset)
  // -------------------------------------------------------------------------

  // On a phone the scenes and the text take turns. The rule is the one of the @media blocks in styles.css.
  const onPhone = () => Boolean(globalThis.matchMedia?.("(max-width: 768px), (max-height: 480px) and (pointer: coarse)").matches);
  function showScenesList(show) {
    if (!onPhone()) return;
    binderCollapsed = !show;
    container.querySelector("#scriv-manuscript-grid")?.classList.toggle("binder-collapsed", binderCollapsed);
  }

  function updateProseStageVisibility() {
    const emptyWrap = container.querySelector("#scriv-empty-wrap");
    const proseStage = container.querySelector("#scriv-prose-stage");
    const scrivStage = container.querySelector("#scriv-scrivenings-stage");
    const typesetStage = container.querySelector("#scriv-typeset-stage");
    const inspector = container.querySelector("#scriv-inspector-strip");

    container.querySelectorAll("[data-prose-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.proseMode === proseMode);
    });

    const singleOnlyRight = ["#scriv-btn-font", "#scriv-btn-mount-lore", "#scriv-btn-hot-t2", "#scriv-btn-split", "#scriv-btn-look", "#scriv-btn-excise", "#scriv-btn-undo", "#scriv-btn-redo", "#scriv-btn-save"];
    const showSingleActions = proseMode === "single";
    for (const sel of singleOnlyRight) {
      container.querySelector(sel)?.classList.toggle("scriv-hidden", !showSingleActions);
    }

    if (proseMode === "scrivenings") {
      emptyWrap?.classList.add("scriv-hidden");
      proseStage?.classList.add("scriv-hidden");
      typesetStage?.classList.add("scriv-hidden");
      inspector?.classList.add("scriv-hidden");
      scrivStage?.classList.remove("scriv-hidden");
      return;
    }

    if (proseMode === "typeset") {
      emptyWrap?.classList.add("scriv-hidden");
      proseStage?.classList.add("scriv-hidden");
      scrivStage?.classList.add("scriv-hidden");
      inspector?.classList.add("scriv-hidden");
      typesetStage?.classList.remove("scriv-hidden");
      return;
    }

    // Single Scene mode
    scrivStage?.classList.add("scriv-hidden");
    typesetStage?.classList.add("scriv-hidden");
    if (currentScene) {
      emptyWrap?.classList.add("scriv-hidden");
      proseStage?.classList.remove("scriv-hidden");
      inspector?.classList.remove("scriv-hidden");
    } else {
      proseStage?.classList.add("scriv-hidden");
      inspector?.classList.add("scriv-hidden");
      emptyWrap?.classList.remove("scriv-hidden");
      renderEmptyState();
    }
  }

  /** The scene in the editor was typed in the view with many scenes. */
  function showTyped() {
    const scene = currentScene && (saveConflict.kept(currentScene.path) || currentScene);
    if (!scene || scene.text === undefined || (scene === currentScene && scene.text === textarea.value)) return;
    currentScene = scene;
    textarea.value = scene.text;
    undoHere.note();
    saveConflict.close();
    saveConflict.showKept();
    syncFrontmatterInspectorFromText();
    updateProseStats();
    updateHeader(sdk.getState());
  }

  async function setProseMode(mode) {
    if (!["single", "scrivenings", "typeset"].includes(mode)) return;
    if (mode !== "single" || currentScene) showScenesList(false);
    proseMode = mode;
    if (mode !== "scrivenings") showTyped();
    updateProseStageVisibility();
    if (mode === "scrivenings") {
      await loadScriveningsGroup({ preserveDirty: true });
    } else if (mode === "typeset") {
      requestAnimationFrame(() => renderTypesetPreview());
    }
  }

  // -------------------------------------------------------------------------
  // Scrivenings Mode (Per-Scene Textareas + Atomic `commit_files` + 409)
  // -------------------------------------------------------------------------

  function getScriveningsDocs() {
    const st = sdk.getState();
    const parentId = currentParentIdForGroup(scriveningsGroup);
    const groupDocs =
      scriveningsGroup === "__all__"
        ? manuscriptDocs
        : manuscriptDocs.filter((d) => d.folder === scriveningsGroup);
    return sortDocsByContainsOrder(groupDocs, st, parentId);
  }

  function updateScriveningsDirtyPill() {
    const pill = container.querySelector("#scriv-scriv-dirty-pill");
    const docs = getScriveningsDocs();
    let dirtyCount = 0;
    let conflictCount = 0;
    let totalWords = 0;
    for (const d of docs) {
      const s = scriveningsState.get(d.path);
      if (!s) continue;
      if (s.content !== s.originalContent) dirtyCount += 1;
      if (s.conflict) conflictCount += 1;
      totalWords += countWords(parseFrontmatter(s.content).body);
    }
    if (pill) {
      pill.textContent = conflictCount
        ? `${dirtyCount} unsaved · ${conflictCount} conflict`
        : `${dirtyCount} unsaved · ${docs.length} scenes`;
      pill.className = `scriv-pill ${conflictCount ? "scriv-pill-spoiler" : dirtyCount ? "scriv-pill-warn" : ""}`;
    }
    if (proseMode === "scrivenings") {
      statusRight.textContent = `${totalWords.toLocaleString()} words · ${formatReadingTime(totalWords)} · ${docs.length} scenes`;
    }
  }

  async function loadScriveningsGroup({ preserveDirty = true } = {}) {
    const groupSel = container.querySelector("#scriv-scriv-group");
    const folders = Array.from(new Set(manuscriptDocs.map((d) => d.folder))).sort();
    if (groupSel) {
      const opts = [
        `<option value="__all__" ${scriveningsGroup === "__all__" ? "selected" : ""}>All Manuscript Scenes (${manuscriptDocs.length})</option>`,
        ...folders.map(
          (f) => `<option value="${escHtml(f)}" ${scriveningsGroup === f ? "selected" : ""}>📁 ${escHtml(f)}</option>`
        ),
      ];
      groupSel.innerHTML = opts.join("");
    }

    const docs = getScriveningsDocs();
    for (let i = 0; i < docs.length; i += SCAN_BATCH_SIZE) {
      const batch = docs.slice(i, i + SCAN_BATCH_SIZE);
      await Promise.all(
        batch.map(async (d) => {
          const left = saveConflict.kept(d.path);
          if (preserveDirty && left) {
            const { meta } = parseFrontmatter(left.text);
            scriveningsState.set(d.path, Object.assign(left, { title: d.title, meta, content: left.text, conflict: left.conflict || null }));
            return;
          }
          try {
            const data = await sdk.files.read(d.path);
            const txt = data.content || "";
            const { meta } = parseFrontmatter(txt);
            scriveningsState.set(d.path, {
              path: d.path,
              title: d.title,
              meta,
              content: txt,
              originalContent: txt,
              contentHash: data.content_hash || d.contentHash || "",
              revision: data.revision || 1,
              conflict: null,
            });
            if (left) saveConflict.putBehind(scriveningsState.get(d.path), saveConflict.typedIn(left));
          } catch {
            // Skip unreadable
          }
        })
      );
    }
    renderScriveningsStage();
  }

  function renderScriveningsStage() {
    const host = container.querySelector("#scriv-scrivenings-scroll");
    if (!host) return;
    const st = sdk.getState();
    const docs = getScriveningsDocs();

    if (!docs.length) {
      host.innerHTML = `
        <div class="scriv-empty-card">
          <h3>📜 Scrivenings View Ready</h3>
          <p>No Markdown scenes found in this group. Add <code>.md</code> files to edit multiple scenes side-by-side with atomic multi-file commit.</p>
        </div>
      `;
      updateScriveningsDirtyPill();
      return;
    }

    const parts = [];
    for (const d of docs) {
      const s = scriveningsState.get(d.path);
      if (!s) continue;
      const dirty = s.content !== s.originalContent;
      const words = countWords(parseFrontmatter(s.content).body);
      const brick = findBrickForPath(st, d.path);
      const tier = brick ? brick.tier : "";
      const chLabel = d.meta?.chapter ? `Ch. ${d.meta.chapter}` : null;
      const lineCount = Math.max(8, Math.min(28, (s.content || "").split("\n").length + 2));

      parts.push(`
        <div class="scriv-scene-crop-divider" data-crop-path="${escHtml(d.path)}">
          <span class="scriv-scene-crop-line"></span>
          <span class="scriv-scene-crop-meta">
            ${chLabel ? `<span>${escHtml(chLabel)}</span><span>·</span>` : ""}
            <span>${escHtml(d.path)}</span>
            <span>·</span>
            <span data-crop-words="${escHtml(d.path)}">${words.toLocaleString()}w</span>
            <span>·</span>
            <span data-crop-hash="${escHtml(d.path)}" title="${escHtml(s.contentHash)}">${escHtml(shortHash(s.contentHash))}</span>
            <span class="scriv-dirty-dot ${dirty ? "" : "scriv-hidden"}" data-crop-dirty="${escHtml(d.path)}" title="Unsaved changes"></span>
          </span>
          <span class="scriv-scene-crop-line"></span>
        </div>
        <div class="scriv-scriv-card ${dirty ? "dirty" : ""} ${s.conflict ? "conflict" : ""}" data-scriv-card="${escHtml(d.path)}">
          <div class="scriv-scriv-card-hdr">
            <span class="scriv-scriv-card-title">
              ${d.spoilerLocked ? "🛡️ " : ""}${escHtml(d.title || d.name)}
              ${d.meta?.pov ? `<span class="scriv-pill scriv-pill-pov">${escHtml(d.meta.pov)}</span>` : ""}
              ${d.meta?.story_time !== undefined && d.meta?.story_time !== "" ? `<span class="scriv-pill scriv-pill-time">🕒 ${escHtml(d.meta.story_time)}</span>` : ""}
            </span>
            <div class="scriv-card-actions-group">
              ${tier ? `<span class="scriv-tier-badge ${escHtml(tier)}">${escHtml(tier)}</span>` : ""}
              <button class="btn btn-xs scriv-scriv-open-single" data-path="${escHtml(d.path)}">Open Single</button>
            </div>
          </div>
          ${
            s.conflict
              ? `
            <div class="scriv-scriv-conflict-banner">
              <span>⚠️ Out-of-band disk edit detected (loaded ${escHtml(shortHash(s.conflict.expected_hash))}, disk ${escHtml(shortHash(s.conflict.current_hash))}) — Refresh or Keep &amp; Force</span>
              <div class="scriv-card-actions-group">
                <button class="btn btn-xs scriv-conflict-refresh" data-path="${escHtml(d.path)}">↻ Refresh From Disk</button>
                <button class="btn btn-xs btn-accent scriv-conflict-force" data-path="${escHtml(d.path)}">⚡ Keep &amp; Force</button>
              </div>
            </div>
          `
              : ""
          }
          <textarea
            class="scriv-scriv-textarea ${useSansFont ? "font-sans" : ""}"
            rows="${lineCount}"
            data-scriv-ta="${escHtml(d.path)}"
            spellcheck="true"
          >${escHtml(s.content)}</textarea>
        </div>
      `);
    }

    host.innerHTML = parts.join("");

    host.querySelectorAll(".scriv-scriv-textarea").forEach((ta) => {
      const p = ta.dataset.scrivTa;
      ta.addEventListener("input", () => {
        const s = scriveningsState.get(p);
        if (!s) return;
        s.content = ta.value;
        saveConflict.note(s, s.content);
        const dirty = s.content !== s.originalContent;
        const card = host.querySelector(`.scriv-scriv-card[data-scriv-card="${CSS.escape(p)}"]`);
        if (card) card.classList.toggle("dirty", dirty);
        const dot = host.querySelector(`[data-crop-dirty="${CSS.escape(p)}"]`);
        if (dot) dot.classList.toggle("scriv-hidden", !dirty);
        const wEl = host.querySelector(`[data-crop-words="${CSS.escape(p)}"]`);
        if (wEl) wEl.textContent = `${countWords(parseFrontmatter(s.content).body).toLocaleString()}w`;
        updateScriveningsDirtyPill();
      });
      ta.addEventListener("keydown", (ev) => {
        if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
          ev.preventDefault();
          saveScriveningsAll();
        }
      });
    });

    host.querySelectorAll(".scriv-scriv-open-single").forEach((btn) => {
      btn.addEventListener("click", async () => {
        proseMode = "single";
        await openScene(btn.dataset.path);
        updateProseStageVisibility();
      });
    });

    host.querySelectorAll(".scriv-conflict-refresh").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.path;
        try {
          const data = await sdk.files.read(p);
          const s = scriveningsState.get(p);
          if (s) {
            const typed = saveConflict.typedIn(s);
            s.content = data.content || "";
            s.originalContent = s.content;
            s.contentHash = data.content_hash || "";
            s.revision = data.revision || s.revision + 1;
            s.conflict = null;
            s.text = s.content;
            saveConflict.putBehind(s, typed);
          }
          renderScriveningsStage();
          setStatus(`Refreshed ${p} from disk (${shortHash(data.content_hash)})`);
        } catch (err) {
          setStatus(`Refresh failed: ${err.message}`);
        }
      });
    });

    host.querySelectorAll(".scriv-conflict-force").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.path;
        const s = scriveningsState.get(p);
        if (!s) return;
        try {
          const fresh = await sdk.files.read(p);
          s.contentHash = fresh.content_hash || "";
          const res = await sdk.files.commit(
            [{ path: p, content: s.content, expected_hash: s.contentHash }],
            { autoMountHot: false }
          );
          const committed = (res.committed || []).find((c) => c.path === p);
          s.originalContent = s.content;
          s.contentHash = committed?.content_hash || s.contentHash;
          s.revision = committed?.revision || s.revision + 1;
          s.conflict = null;
          saveConflict.saved(s);
          docMetaCache.delete(p);
          if (currentScene && currentScene.path === p) {
            currentScene.content = s.content;
            currentScene.originalContent = s.content;
            currentScene.contentHash = s.contentHash;
            currentScene.revision = s.revision;
            textarea.value = s.content;
          }
          await sdk.refreshState();
          await scanManuscriptWorkspace(false);
          renderScriveningsStage();
          setStatus(`Force-saved ${p} (${shortHash(s.contentHash)})`);
        } catch (err) {
          setStatus(`Force save error: ${err.message}`);
        }
      });
    });

    updateScriveningsDirtyPill();
  }

  async function saveScriveningsAll() {
    const docs = getScriveningsDocs();
    const dirtyEdits = [];
    for (const d of docs) {
      const s = scriveningsState.get(d.path);
      if (!s) continue;
      if (s.content !== s.originalContent) {
        dirtyEdits.push({
          path: s.path,
          content: s.content,
          expected_hash: s.contentHash || null,
        });
      }
    }
    if (!dirtyEdits.length) {
      setStatus("Scrivenings: all scenes are already saved.");
      return { ok: true, committed: [] };
    }
    setStatus(`Atomically committing ${dirtyEdits.length} scene(s)…`);
    try {
      const res = await sdk.files.commit(dirtyEdits, { autoMountHot: false });
      const committedMap = new Map((res.committed || []).map((c) => [c.path, c]));
      for (const edit of dirtyEdits) {
        const s = scriveningsState.get(edit.path);
        const info = committedMap.get(edit.path);
        if (s) {
          s.originalContent = edit.content;
          s.contentHash = info?.content_hash || s.contentHash;
          s.revision = info?.revision || s.revision + 1;
          s.conflict = null;
          saveConflict.saved(s);
        }
        docMetaCache.delete(edit.path);
        if (currentScene && currentScene !== s && currentScene.path === edit.path) {
          currentScene.content = edit.content;
          currentScene.originalContent = edit.content;
          currentScene.contentHash = info?.content_hash || currentScene.contentHash;
          currentScene.revision = info?.revision || currentScene.revision + 1;
          textarea.value = edit.content;
          undoHere.opened();
        }
      }
      await sdk.refreshState();
      await scanManuscriptWorkspace(false);
      renderScriveningsStage();
      setStatus(`Saved ${dirtyEdits.length} scene(s) atomically (1 undo entry)`);
      return { ok: true, res };
    } catch (err) {
      if (err.status === 409 || err.payload?.error === "commit_conflict") {
        const conflicts = Array.isArray(err.payload?.conflicts) ? err.payload.conflicts : [];
        const conflictMap = new Map(conflicts.map((c) => [c.path, c]));
        for (const s of scriveningsState.values()) {
          s.conflict = conflictMap.get(s.path) || null;
        }
        renderScriveningsStage();
        setStatus(`409 Commit Conflict on ${conflicts.length} scene(s) — zero files written; all edits preserved`);
        return { ok: false, status: 409, conflicts };
      }
      setStatus(`Scrivenings save error: ${err.message}`);
      return { ok: false, error: err.message };
    }
  }

  // -------------------------------------------------------------------------
  // Single-Scene Prose + Frontmatter + Sidecar Margin Comments
  // -------------------------------------------------------------------------

  function updateProseStats() {
    if (!currentScene) {
      statusRight.textContent = "0 words · 0 min read";
      return;
    }
    const { body } = parseFrontmatter(textarea.value || "");
    const words = countWords(body);
    const lines = Math.max(1, (textarea.value || "").split("\n").length);
    statusRight.textContent = `${words.toLocaleString()} words · ${formatReadingTime(words)} · ${lines} lines · rev v${currentScene.revision}`;
  }

  function getSelectionLineRange() {
    const txt = textarea.value || "";
    const s = textarea.selectionStart ?? 0;
    const e = textarea.selectionEnd ?? s;
    if (e <= s) return { startLine: null, endLine: null, quote: "" };
    const startLine = txt.slice(0, s).split("\n").length;
    const endLine = txt.slice(0, e).split("\n").length;
    const quote = txt.slice(s, e).replace(/\s+/g, " ").trim().slice(0, 160);
    return { startLine, endLine, quote };
  }

  function updateCommentRangeIndicator() {
    const pill = container.querySelector("#scriv-cmt-range-pill");
    if (!pill) return;
    const { startLine, endLine } = getSelectionLineRange();
    if (startLine !== null) {
      pill.textContent = startLine === endLine ? `Line ${startLine}` : `Lines ${startLine}–${endLine}`;
      pill.className = "scriv-pill scriv-pill-pov";
    } else {
      pill.textContent = "Scene Note";
      pill.className = "scriv-pill";
    }
  }

  function setInspectorTab(tabName) {
    inspectorTab = tabName === "comments" ? "comments" : "frontmatter";
    container.querySelectorAll(".scriv-insp-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.inspTab === inspectorTab);
    });
    container.querySelector("#scriv-insp-fm-pane")?.classList.toggle("scriv-hidden", inspectorTab !== "frontmatter");
    container.querySelector("#scriv-insp-cmt-pane")?.classList.toggle("scriv-hidden", inspectorTab !== "comments");
    const applyBtn = container.querySelector("#scriv-btn-apply-fm");
    if (applyBtn) applyBtn.classList.toggle("scriv-hidden", inspectorTab !== "frontmatter");
    if (inspectorTab === "comments") {
      updateCommentRangeIndicator();
      renderMarginComments();
    }
  }

  async function loadCommentsForCurrentScene() {
    if (!currentScene) {
      currentSceneComments = [];
      renderMarginComments();
      return;
    }
    try {
      const res = await sdk.comments.list(currentScene.path, { includeResolved: true });
      currentSceneComments = Array.isArray(res?.comments) ? res.comments : [];
    } catch {
      currentSceneComments = [];
    }
    renderMarginComments();
  }

  function renderMarginComments() {
    const badge = container.querySelector("#scriv-cmt-badge");
    const listEl = container.querySelector("#scriv-cmt-list");
    const openCount = currentSceneComments.filter((c) => !c.resolved).length;
    if (badge) {
      badge.textContent = String(openCount);
      badge.classList.toggle("empty", openCount === 0);
      badge.title = `${openCount} unresolved · ${currentSceneComments.length} total`;
    }
    if (!listEl) return;

    if (!currentSceneComments.length) {
      listEl.innerHTML = `<div class="scriv-doc-path">No margin comments on this scene yet. Select a passage or add a note above — sidecar comments never alter prose.</div>`;
      return;
    }

    listEl.innerHTML = currentSceneComments
      .map((c) => {
        const cat = String(c.category || "author").toLowerCase();
        const clearanceLabel =
          c.clearance_rank === null || c.clearance_rank === undefined
            ? "Omniscient"
            : `≤ Rank ${c.clearance_rank}`;
        const clearanceCls =
          c.clearance_rank === null || c.clearance_rank === undefined
            ? "scriv-pill"
            : "scriv-pill scriv-pill-horizon";
        const hasLines = c.start_line !== null && c.start_line !== undefined;
        const lineLabel = hasLines
          ? c.end_line && c.end_line !== c.start_line
            ? `L${c.start_line}–${c.end_line}`
            : `L${c.start_line}`
          : "";
        return `
          <div class="scriv-comment-card cat-${escHtml(cat)} ${c.resolved ? "resolved" : ""}" data-cmt-id="${escHtml(c.id)}">
            <div class="scriv-comment-top">
              <div class="scriv-card-actions-group">
                <span class="scriv-pill">${escHtml(cat)}</span>
                <span class="${clearanceCls}" title="Zero Write-Down clearance level">${escHtml(clearanceLabel)}</span>
                ${
                  c.passage_gone
                    ? `<span class="scriv-pill scriv-pill-draft">passage gone</span>`
                    : hasLines
                    ? `<button class="btn btn-xs scriv-cmt-jump" data-start="${escHtml(c.start_line)}" data-end="${escHtml(c.end_line || c.start_line)}" data-label="${escHtml(c.author || cat)}">📍 ${escHtml(lineLabel)}</button>`
                    : ""
                }
                <span class="scriv-doc-path">${escHtml(c.author || "author")}</span>
              </div>
              <div class="scriv-card-actions-group">
                <button class="btn btn-xs ${c.resolved ? "" : "btn-emerald"} scriv-cmt-resolve" data-cid="${escHtml(c.id)}" data-next-resolved="${c.resolved ? "false" : "true"}">
                  ${c.resolved ? "↺ Reopen" : "✓ Resolve"}
                </button>
              </div>
            </div>
            ${c.quote ? `<div class="scriv-comment-quote">“${escHtml(c.quote)}”</div>` : ""}
            <div class="scriv-comment-text">${escHtml(c.text)}</div>
          </div>
        `;
      })
      .join("");

    listEl.querySelectorAll(".scriv-cmt-jump").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sLine = Math.max(1, Number(btn.dataset.start));
        const eLine = Math.max(sLine, Number(btn.dataset.end || sLine));
        highlightInfo = { startLine: sLine, endLine: eLine, label: `Margin Note (${btn.dataset.label || "note"})` };
        renderHighlightBanner();
        selectTextareaLines(sLine, eLine);
      });
    });

    listEl.querySelectorAll(".scriv-cmt-resolve").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!currentScene) return;
        const cid = btn.dataset.cid;
        const nextRes = btn.dataset.nextResolved === "true";
        try {
          await sdk.comments.resolve(cid, { resolved: nextRes, path: currentScene.path });
          await refreshAllCommentCounts();
          await loadCommentsForCurrentScene();
          renderBinderList();
          if (activeTab === "outliner") renderOutliner();
          if (activeTab === "corkboard") renderCorkboard();
          setStatus(nextRes ? "Resolved margin comment" : "Reopened margin comment");
        } catch (err) {
          setStatus(`Resolve failed: ${err.message}`);
        }
      });
    });
  }

  function syncFrontmatterInspectorFromText() {
    const { meta } = parseFrontmatter(textarea.value || "");
    const setVal = (sel, v) => {
      const el = container.querySelector(sel);
      if (el) el.value = v ?? "";
    };
    setVal("#scriv-fm-chapter", meta.chapter ?? "");
    setVal("#scriv-fm-order-rank", meta.order_rank ?? "");
    setVal("#scriv-fm-story-time", meta.story_time ?? "");
    setVal("#scriv-fm-pov", meta.pov ?? "");
    setVal("#scriv-fm-status", meta.status ?? "");
    setVal("#scriv-fm-location", meta.location ?? "");
    setVal(
      "#scriv-fm-characters",
      Array.isArray(meta.characters) ? meta.characters.join(", ") : (meta.characters ?? "")
    );
    setVal(
      "#scriv-fm-depends-on",
      Array.isArray(meta.depends_on) ? meta.depends_on.join(", ") : (meta.depends_on ?? "")
    );
    setVal("#scriv-fm-synopsis", meta.synopsis ?? "");
    const spEl = container.querySelector("#scriv-fm-spoiler");
    if (spEl) spEl.value = isSpoilerLockedMeta(meta) ? "true" : "false";

    const spBadge = container.querySelector("#scriv-doc-spoiler");
    if (spBadge) spBadge.classList.toggle("scriv-hidden", !isSpoilerLockedMeta(meta));

    renderLinkedLoreStrip(meta);
  }

  function findMatchingLoreDocsForScene(scenePath, meta, st) {
    const matches = new Map();
    const names = new Set();
    if (meta.pov) names.add(String(meta.pov).trim().toLowerCase());
    if (Array.isArray(meta.characters)) {
      for (const c of meta.characters) names.add(String(c).trim().toLowerCase());
    }
    if (meta.location) names.add(String(meta.location).trim().toLowerCase());

    for (const d of manuscriptDocs) {
      if (d.path === scenePath) continue;
      const stem = d.name.replace(/\.[^.]+$/, "").toLowerCase();
      const titleLow = String(d.title || "").toLowerCase();
      for (const nm of names) {
        if (!nm) continue;
        // The first word of a full name is no proof. Whom it means, the links below know.
        if (stem === nm || titleLow.includes(nm)) {
          matches.set(d.path, {
            label: d.title || d.name,
            kind: d.folder.toLowerCase().includes("loc") ? "location" : "lore",
            path: d.path,
            entityId: d.entityId,
          });
        }
      }
    }

    const sceneEnt = findEntityForPath(st, scenePath);
    if (sceneEnt && st) {
      for (const e of st.edges || []) {
        if (!["appears_in", "located_in", "set_in", "mentions"].includes(e.rel)) continue;
        let otherId = null;
        if (e.from === sceneEnt.id) otherId = e.to;
        else if (e.to === sceneEnt.id) otherId = e.from;
        if (!otherId) continue;
        const other = st.entities?.[otherId];
        if (!other) continue;
        const p = other.uri?.startsWith("file://") ? other.uri.slice(7) : null;
        const key = p || otherId;
        if (!matches.has(key)) {
          matches.set(key, {
            label: other.title || otherId,
            kind: other.kind || e.rel,
            path: p,
            entityId: otherId,
          });
        }
      }
    }

    return Array.from(matches.values());
  }

  function renderLinkedLoreStrip(meta) {
    const row = container.querySelector("#scriv-linked-lore-row");
    if (!row || !currentScene) return;
    const st = sdk.getState();
    const linked = findMatchingLoreDocsForScene(currentScene.path, meta || {}, st);
    const fmChars = Array.isArray(meta?.characters) ? meta.characters : [];
    const chips = [];

    for (const item of linked) {
      const brick = item.path ? findBrickForPath(st, item.path) : (st?.activeBricks || []).find((b) => b.id === item.entityId);
      const mounted = Boolean(brick && brick.tier !== "T4");
      chips.push(`
        <span class="scriv-pill">
          <span>🧭 ${escHtml(item.label)}</span>
          ${item.path ? `<button class="btn btn-xs scriv-strip-open" data-path="${escHtml(item.path)}">Open</button>` : ""}
          <button class="btn btn-xs ${mounted ? "btn-emerald" : "btn-accent"} scriv-strip-mount" data-path="${escHtml(item.path || "")}" data-eid="${escHtml(item.entityId || "")}">
            ${mounted ? `${escHtml(brick.tier)} ✓` : "+ T1"}
          </button>
        </span>
      `);
    }

    for (const cname of fmChars) {
      const already = linked.some((x) => x.label.toLowerCase().includes(String(cname).toLowerCase()));
      if (!already) {
        chips.push(`<span class="scriv-pill scriv-pill-pov">👤 ${escHtml(cname)}</span>`);
      }
    }
    if (meta?.location && !linked.some((x) => x.label.toLowerCase().includes(String(meta.location).toLowerCase()))) {
      chips.push(`<span class="scriv-pill">📍 ${escHtml(meta.location)}</span>`);
    }

    row.innerHTML = chips.length
      ? `<span class="scriv-doc-path">Linked Lore:</span>${chips.join("")}`
      : `<span class="scriv-doc-path">Linked Lore: add <code>pov</code>, <code>characters</code>, or <code>location</code> frontmatter to link lore cards for 1-click T1 mount.</span>`;

    row.querySelectorAll(".scriv-strip-open").forEach((b) => {
      b.addEventListener("click", () => openScene(b.dataset.path));
    });
    row.querySelectorAll(".scriv-strip-mount").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          if (b.dataset.path) {
            await sdk.kv.mountFile(b.dataset.path, "T1");
          } else if (b.dataset.eid) {
            await sdk.kv.mountEntity(b.dataset.eid, "T1");
          }
          await sdk.refreshState();
          setStatus(`Mounted linked lore (${b.dataset.path || b.dataset.eid}) as T1`);
        } catch (err) {
          setStatus(`Mount lore blocked: ${err.message}`);
        }
      });
    });
  }

  function updateHeader(st) {
    updateBookLensButton(st);
    const titleEl = container.querySelector("#scriv-doc-title");
    const tierEl = container.querySelector("#scriv-doc-tier");
    if (!currentScene) {
      if (titleEl) titleEl.textContent = "Manuscript Workbench";
      if (tierEl) {
        tierEl.className = "scriv-tier-badge";
        tierEl.textContent = "unmounted";
      }
      return;
    }
    const dirty = textarea.value !== currentScene.originalContent ? " •" : "";
    const { meta, body } = parseFrontmatter(textarea.value || "");
    const heads = extractHeadings(body);
    const niceTitle = computeAdaptiveTitle(meta, heads, body, currentScene.path.split("/").pop());
    if (titleEl) {
      titleEl.textContent = `${niceTitle}${dirty}`;
      titleEl.title = currentScene.path;
    }
    const brick = findBrickForPath(st, currentScene.path);
    const tier = brick ? brick.tier : "unmounted";
    if (tierEl) {
      tierEl.className = `scriv-tier-badge ${brick ? tier : ""}`;
      tierEl.textContent = brick ? `${tier} (${brick.tokens}t)` : "unmounted";
    }
    const spBadge = container.querySelector("#scriv-doc-spoiler");
    if (spBadge) spBadge.classList.toggle("scriv-hidden", !isSpoilerLockedMeta(meta));
    renderLinkedLoreStrip(meta);
  }

  function renderEmptyState() {
    const emptyWrap = container.querySelector("#scriv-empty-wrap");
    if (!emptyWrap || currentScene || proseMode !== "single") return;

    const sampleDocs = manuscriptDocs.slice(0, 8);
    const mdButtons = sampleDocs.length
      ? sampleDocs
          .map(
            (d) =>
              `<button class="btn btn-xs btn-accent scriv-empty-open" data-path="${escHtml(d.path)}">📄 ${escHtml(d.path)}</button>`
          )
          .join("")
      : `<span class="scriv-doc-path">${workspaceScannedOnce ? "No Markdown files found yet — select any file from the left Workspace rail." : "Scanning workspace Markdown files…"}</span>`;

    emptyWrap.innerHTML = `
      <div class="scriv-empty-card">
        <h3>📖 Chronicler 3-Projection Workbench</h3>
        <p>
          Designed for novels, books, design docs, and worldbuilding vaults. Switch seamlessly between
          <strong>Prose / Scrivenings / Typeset</strong>, <strong>Cards &amp; POV Swimlanes</strong>,
          <strong>Sortable Table</strong>, and <strong>Lore &amp; Spoiler Shield</strong> with
          sidecar margin comments and human-controlled Knowledge Horizons.
        </p>
        <pre class="scriv-fm-sample">---
chapter: 1
order_rank: 1
story_time: Day 1 · 21:00
pov: Elena Vance
status: draft
location: Old Harbor
characters: [Elena, Marcus]
synopsis: Elena finds a coded ledger on the fogbound pier.
---

# Chapter 1: The Harbor Ledger

The foghorn sounded twice before she saw the brass lantern…</pre>
        <div>
          <div class="scriv-binder-group-hdr" style="padding-left:0;">Open an existing Markdown file in this workspace</div>
          <div class="scriv-quick-md-list">${mdButtons}</div>
        </div>
        <div class="scriv-card-actions-group">
          <button id="scriv-empty-book-lens" class="btn btn-xs btn-emerald">✨ Create Book Lens (Spoiler-Safe)</button>
          <button id="scriv-empty-scrivenings" class="btn btn-xs btn-accent">📜 Open Scrivenings</button>
          <button id="scriv-empty-corkboard" class="btn btn-xs">🗂 Open Cards</button>
          <button id="scriv-empty-outliner" class="btn btn-xs">📊 Open Table</button>
          <button id="scriv-empty-lore" class="btn btn-xs">🧭 Spoiler Shield</button>
        </div>
      </div>
    `;

    emptyWrap.querySelectorAll(".scriv-empty-open").forEach((b) => {
      b.addEventListener("click", () => openScene(b.dataset.path));
    });
    emptyWrap.querySelector("#scriv-empty-book-lens")?.addEventListener("click", () => {
      ensureAndActivateBookLens().catch((err) => setStatus(err.message));
    });
    emptyWrap.querySelector("#scriv-empty-scrivenings")?.addEventListener("click", () => {
      setProseMode("scrivenings");
    });
    emptyWrap.querySelector("#scriv-empty-corkboard")?.addEventListener("click", () => {
      sdk.ui.openTab("corkboard");
    });
    emptyWrap.querySelector("#scriv-empty-outliner")?.addEventListener("click", () => {
      sdk.ui.openTab("outliner");
    });
    emptyWrap.querySelector("#scriv-empty-lore")?.addEventListener("click", () => {
      sdk.ui.openTab("lore");
    });
  }

  const unsavedDot = (path) => (saveConflict.kept(path) ? `<span class="scriv-dirty-dot" role="img" aria-label="Not saved yet" title="Not saved yet"></span>` : "");

  /** Files that are not there any more, but have unsaved text. */
  function goneDocs() {
    const there = new Set(manuscriptDocs.map((d) => d.path));
    return saveConflict.paths().filter((p) => !there.has(p) && MD_EXTS.has(`.${p.split(".").pop().toLowerCase()}`)).map((path) => {
      const { meta, body } = parseFrontmatter(saveConflict.kept(path).text);
      const name = path.split("/").pop();
      return { path, name, folder: folderOfPath(path), title: computeAdaptiveTitle(meta, extractHeadings(body), body, name), meta, wordCount: countWords(body) };
    });
  }

  function renderBinderList() {
    const host = container.querySelector("#scriv-binder-list");
    if (!host) return;
    const st = sdk.getState();
    const q = binderFilter.trim().toLowerCase();

    const filtered = [...manuscriptDocs, ...goneDocs()].filter((d) => {
      if (!q) return true;
      return (
        d.path.toLowerCase().includes(q) ||
        String(d.title || "").toLowerCase().includes(q) ||
        String(d.meta?.pov || "").toLowerCase().includes(q) ||
        String(d.meta?.status || "").toLowerCase().includes(q)
      );
    });

    if (!filtered.length) {
      host.innerHTML = `<div class="scriv-doc-path" style="padding:10px;">${workspaceScannedOnce ? "No matching Markdown scenes." : "Scanning workspace…"}</div>`;
      return;
    }

    const groups = new Map();
    for (const d of filtered) {
      if (!groups.has(d.folder)) groups.set(d.folder, []);
      groups.get(d.folder).push(d);
    }

    const parts = [];
    for (const [folder, items] of groups.entries()) {
      const sorted = sortDocsByContainsOrder(items, st, currentParentIdForGroup(folder));
      const rows = sorted
        .map((d) => {
          const brick = findBrickForPath(st, d.path);
          const tier = brick ? brick.tier : "";
          const isActive = currentScene?.path === d.path;
          const status = d.meta?.status ? String(d.meta.status).toLowerCase() : "";
          const statusCls = status === "final" ? "scriv-pill-final" : (status === "revised" ? "scriv-pill-revised" : "scriv-pill-draft");
          const cInfo = commentCountsByPath.get(d.path);
          const openNotes = cInfo?.open || 0;
          return `
            <button class="scriv-binder-item ${isActive ? "active" : ""}" data-path="${escHtml(d.path)}">
              <div class="scriv-binder-item-row">
                <span class="scriv-binder-item-title">${d.spoilerLocked ? "🛡️ " : ""}${escHtml(d.title || d.name)}</span>
                <span class="scriv-card-actions-group">
                  ${unsavedDot(d.path)}
                  ${openNotes ? `<span class="scriv-presence-dot" title="${openNotes} open margin comment(s)">${openNotes}</span>` : ""}
                  ${tier ? `<span class="scriv-tier-badge ${escHtml(tier)}">${escHtml(tier)}</span>` : ""}
                </span>
              </div>
              <div class="scriv-binder-item-meta">
                ${d.meta?.chapter ? `<span>Ch.${escHtml(d.meta.chapter)}</span>` : ""}
                ${d.meta?.pov ? `<span class="scriv-pill scriv-pill-pov">${escHtml(d.meta.pov)}</span>` : ""}
                ${status ? `<span class="scriv-pill ${statusCls}">${escHtml(status)}</span>` : ""}
                <span>${d.wordCount.toLocaleString()}w</span>
                ${d.hidden ? `<span>${escHtml(d.hidden)}</span>` : ""}
              </div>
            </button>
          `;
        })
        .join("");

      parts.push(`
        <div>
          <div class="scriv-binder-group-hdr">
            <span>📁 ${escHtml(folder)}</span>
            <span>${sorted.length}</span>
          </div>
          ${rows}
        </div>
      `);
    }

    host.innerHTML = parts.join("");
    host.querySelectorAll(".scriv-binder-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (proseMode === "scrivenings") {
          const target = container.querySelector(`.scriv-scriv-card[data-scriv-card="${CSS.escape(btn.dataset.path)}"]`);
          if (target) {
            target.scrollIntoView({ behavior: "smooth", block: "start" });
            return;
          }
        }
        openScene(btn.dataset.path);
      });
    });
  }

  async function openScene(relPath, { mountHot = false, openCommentsTab = false, fromDisk = false } = {}) {
    try {
      const data = await sdk.files.read(relPath).catch((err) => {
        if (fromDisk) throw err;
        return saveConflict.gone(err, relPath);
      });
      const left = fromDisk ? null : saveConflict.kept(data.path, data);
      const stays = Boolean(left) && left === currentScene;
      currentScene = left || {
        path: data.path,
        content: data.content,
        originalContent: data.content,
        contentHash: data.content_hash || "",
        revision: data.revision || 1,
        mode: data.mode,
        brick_id: data.brick_id,
        kv_tier: data.kv_tier,
      };
      const text = left ? left.text : data.content || "";
      if (textarea.value !== text) textarea.value = text;
      if (!stays) {
        saveConflict.close();
        saveConflict.showKept();
      }
      undoHere.opened();
      showScenesList(false);
      highlightInfo = null;
      renderHighlightBanner();
      if (proseMode === "scrivenings") proseMode = "single";
      updateProseStageVisibility();
      syncFrontmatterInspectorFromText();
      updateProseStats();
      setStatus(data.gone ? `${data.path} is not there any more` : `Opened ${data.path}`);

      await loadCommentsForCurrentScene();
      const { hasFrontmatter } = parseFrontmatter(text);
      const inspEl = container.querySelector("#scriv-inspector-strip");
      const togBtn = container.querySelector("#scriv-btn-toggle-inspector");
      if (openCommentsTab) {
        inspectorCollapsed = false;
        inspEl?.classList.remove("collapsed");
        if (togBtn) togBtn.textContent = "▾";
        setInspectorTab("comments");
      } else if (onPhone() || (!hasFrontmatter && currentSceneComments.length === 0)) {
        // Give full vertical writing room on plain Markdown/RFC docs without frontmatter or comments
        inspectorCollapsed = true;
        inspEl?.classList.add("collapsed");
        if (togBtn) togBtn.textContent = "▸";
      } else {
        inspectorCollapsed = false;
        inspEl?.classList.remove("collapsed");
        if (togBtn) togBtn.textContent = "▾";
      }

      if (mountHot) {
        await sdk.kv.promoteHot(data.path, true);
        await sdk.refreshState();
      }
      updateHeader(sdk.getState());
      renderBinderList();
      if (proseMode === "typeset") renderTypesetPreview();
      return { ok: true, path: data.path, revision: currentScene.revision };
    } catch (err) {
      setStatus(`Open failed: ${err.message}`);
      return { ok: false, error: err.message };
    }
  }

  // One save after the other: the next one has to know what the last one wrote.
  let saving = Promise.resolve();
  function saveCurrentScene(how) {
    if (proseMode === "scrivenings" && !how) {
      return saveScriveningsAll();
    }
    const scene = currentScene;
    if (!scene) return { ok: false, error: "No scene open" };
    const content = textarea.value;
    saveConflict.note(scene, content);
    saving = saving.then(() => saveScene(scene, content, how));
    return saving;
  }

  async function saveScene(scene, content, { hash = scene.contentHash || null, to = scene.path } = {}) {
    setStatus("Saving scene + patching Hot T2…");
    try {
      const res = await sdk.files.write(to, content, {
        autoMountHot: true,
        expectedHash: hash,
      });
      docMetaCache.delete(scene.path);
      const from = scene.path;
      scene.path = to;
      scene.originalContent = content;
      scene.revision = res.revision || scene.revision + 1;
      scene.contentHash = res.content_hash;
      docMetaCache.delete(to);
      saveConflict.saved(scene);
      undoHere.saved(scene, from);
      await sdk.refreshState();
      await scanManuscriptWorkspace(false);
      updateHeader(sdk.getState());
      updateProseStats();
      if (proseMode === "typeset") renderTypesetPreview();
      if (scene === currentScene) await loadCommentsForCurrentScene();  // the lines of notes may have moved
      setStatus(`Saved ${to} (rev v${scene.revision}) → Hot T2`);
      return { ok: true, revision: scene.revision };
    } catch (err) {
      setStatus((scene === currentScene && saveConflict.show(err, to)) || `Save error: ${err.message}`);
      return { ok: false, error: err.message };
    }
  }

  function renderHighlightBanner() {
    const banner = container.querySelector("#scriv-highlight-banner");
    const textEl = container.querySelector("#scriv-highlight-text");
    if (!banner || !textEl) return;
    if (!highlightInfo) {
      banner.classList.add("hidden");
      return;
    }
    banner.classList.remove("hidden");
    textEl.textContent = `✨ ${highlightInfo.label || "Highlighted Passage"} (Lines ${highlightInfo.startLine}–${highlightInfo.endLine})`;
  }

  function selectTextareaLines(startLine, endLine) {
    const lines = (textarea.value || "").split("\n");
    const sIdx = Math.max(0, Math.min(lines.length - 1, Number(startLine) - 1));
    const eIdx = Math.max(sIdx, Math.min(lines.length - 1, Number(endLine) - 1));
    let startChar = 0;
    for (let i = 0; i < sIdx; i++) startChar += lines[i].length + 1;
    let endChar = startChar;
    for (let i = sIdx; i <= eIdx; i++) endChar += lines[i].length + (i < eIdx ? 1 : 0);
    textarea.focus();
    textarea.setSelectionRange(startChar, endChar);
    const approxLinePx = useSansFont ? 23.5 : 27;
    textarea.scrollTop = Math.max(0, (sIdx - 3) * approxLinePx);
  }

  // -------------------------------------------------------------------------
  // Tab 2: Cards (Linear Grid | POV Swimlanes + Telling Order | Story Time)
  // -------------------------------------------------------------------------

  async function persistSceneReorder(parentId, orderedDocs) {
    const st = sdk.getState();
    const orderedIds = [];
    if (!st?.entities?.[parentId]) {
      const isSynthetic = parentId === "manuscript_root" || parentId.startsWith("folder:");
      await sdk.graph.upsertEntity({
        id: parentId,
        kind: "chapter",
        title: parentId.replace(/^folder:/, ""),
        meta: isSynthetic ? { synthetic: true } : {},
      });
    }
    for (const d of orderedDocs) {
      let eid = findEntityForPath(st, d.path)?.id;
      if (!eid) {
        const up = await sdk.graph.upsertEntity({
          id: slugifyId("ent", d.path), // if another file has it, the server gives this one its own
          kind: "file",
          title: d.title || d.name,
          uri: `file://${d.path}`,
          tags: d.spoilerLocked ? ["spoiler_locked"] : [],
          meta: { path: d.path, ...(d.meta || {}), word_count: d.wordCount },
        });
        eid = up.entity.id;
      }
      d.entityId = eid;
      orderedIds.push(eid);
    }
    await sdk.graph.reorder(parentId, orderedIds);
    await sdk.refreshState();
    setStatus(`Reordered ${orderedIds.length} scenes under ${parentId} (undoable via ↶ Undo)`);
    renderBinderList();
    renderCorkboard();
    if (activeTab === "outliner") renderOutliner();
  }

  function computeDependencyLint(ordered) {
    const posByPath = new Map();
    const posByName = new Map();
    const posByStem = new Map();
    const posById = new Map();

    ordered.forEach((d, idx) => {
      const p = String(d.path || "");
      const pNoExt = p.replace(/\.[^/.]+$/, "");
      const nm = String(d.name || p.split("/").pop() || "");
      const stem = nm.replace(/\.[^.]+$/, "");
      posByPath.set(p, idx);
      posByPath.set(p.toLowerCase(), idx);
      if (pNoExt) {
        posByPath.set(pNoExt, idx);
        posByPath.set(pNoExt.toLowerCase(), idx);
      }
      if (nm) {
        if (!posByName.has(nm)) posByName.set(nm, idx);
        if (!posByName.has(nm.toLowerCase())) posByName.set(nm.toLowerCase(), idx);
      }
      if (stem) {
        if (!posByStem.has(stem)) posByStem.set(stem, idx);
        if (!posByStem.has(stem.toLowerCase())) posByStem.set(stem.toLowerCase(), idx);
      }
      if (d.entityId) {
        posById.set(String(d.entityId), idx);
      }
    });

    const resolveDepIndex = (rawRef) => {
      let ref = String(rawRef || "").trim();
      if (!ref) return -1;
      if (ref.startsWith("file://")) ref = ref.slice(7);
      ref = ref.replace(/^\.\/+/, "").replace(/^\/+/, "").replace(/\\/g, "/");
      if (!ref) return -1;
      const refLow = ref.toLowerCase();
      const refNoExt = ref.replace(/\.[^/.]+$/, "");
      const leaf = ref.split("/").pop() || ref;
      const leafStem = leaf.replace(/\.[^.]+$/, "");
      if (posById.has(ref)) return posById.get(ref);
      if (posByPath.has(ref)) return posByPath.get(ref);
      if (posByPath.has(refLow)) return posByPath.get(refLow);
      if (posByPath.has(refNoExt)) return posByPath.get(refNoExt);
      if (posByPath.has(refNoExt.toLowerCase())) return posByPath.get(refNoExt.toLowerCase());
      if (posByName.has(leaf)) return posByName.get(leaf);
      if (posByName.has(leaf.toLowerCase())) return posByName.get(leaf.toLowerCase());
      if (posByStem.has(leafStem)) return posByStem.get(leafStem);
      if (posByStem.has(leafStem.toLowerCase())) return posByStem.get(leafStem.toLowerCase());
      return -1;
    };

    const byPath = new Map();
    let totalViolations = 0;

    ordered.forEach((d, i) => {
      const rawDeps = d.meta?.depends_on;
      const deps = Array.isArray(rawDeps)
        ? rawDeps
        : typeof rawDeps === "string" && rawDeps.trim()
          ? rawDeps.split(",").map((x) => x.trim()).filter(Boolean)
          : [];
      if (!deps.length) return;
      const seenPrereq = new Set();
      const violations = [];
      for (const dep of deps) {
        const j = resolveDepIndex(dep);
        if (j < 0 || j === i) continue;
        if (j > i) {
          const p = ordered[j];
          if (seenPrereq.has(p.path)) continue;
          seenPrereq.add(p.path);
          violations.push({
            prereqTitle: p.title || p.name,
            prereqPath: p.path,
            prereqIdx: j + 1,
          });
        }
      }
      if (violations.length) {
        byPath.set(d.path, violations);
        totalViolations += violations.length;
      }
    });

    return { byPath, totalViolations };
  }

  function renderSceneCardHtml(d, idx, totalCount, st, { allowReorder, violations = [] }) {
    const brick = findBrickForPath(st, d.path);
    const tier = brick ? brick.tier : "";
    const mounted = Boolean(brick && brick.tier !== "T4");
    const status = d.meta?.status ? String(d.meta.status).toLowerCase() : "";
    const statusCls = status === "final" ? "scriv-pill-final" : (status === "revised" ? "scriv-pill-revised" : "scriv-pill-draft");
    const watermarkHtml = ["draft", "revised", "final"].includes(status)
      ? `<span class="scriv-card-watermark wm-${escHtml(status)}" aria-hidden="true">${escHtml(status.toUpperCase())}</span>`
      : "";
    const chars = Array.isArray(d.meta?.characters) ? d.meta.characters.slice(0, 4) : [];
    const cInfo = commentCountsByPath.get(d.path);
    const openNotes = cInfo?.open || 0;
    const hasStoryTime = d.meta?.story_time !== undefined && String(d.meta.story_time).trim() !== "";
    const hasDepViolation = Array.isArray(violations) && violations.length > 0;
    const cardCls = [
      "scriv-index-card",
      !allowReorder ? "no-drag" : "",
      tier ? `tier-${tier}` : "",
      d.spoilerLocked ? "spoiler-card" : "",
      hasDepViolation ? "dep-violation" : "",
    ]
      .filter(Boolean)
      .join(" ");

    const depWarnHtml = hasDepViolation
      ? `<div class="scriv-dep-warn-list">${violations
          .map(
            (v) =>
              `<span class="scriv-dep-warn-pill" title="Requires ${escHtml(v.prereqPath)} before this scene">⚠️ Setup Order: needs #${v.prereqIdx} ${escHtml(v.prereqTitle)} first</span>`
          )
          .join("")}</div>`
      : "";

    return `
      <div class="${cardCls}" ${allowReorder ? 'draggable="true"' : ""} data-card-idx="${idx}" data-card-id="${escHtml(d.entityId)}" data-card-path="${escHtml(d.path)}">
        ${watermarkHtml}
        <div class="scriv-card-top">
          <span class="scriv-card-order">#${idx + 1}</span>
          <span class="scriv-card-title">${escHtml(d.title || d.name)}</span>
          ${unsavedDot(d.path)}
          <span class="scriv-tier-badge ${escHtml(tier)}">${tier || "—"}</span>
        </div>
        <div class="scriv-card-badges">
          ${d.meta?.chapter ? `<span class="scriv-pill">Ch. ${escHtml(d.meta.chapter)}</span>` : ""}
          ${d.meta?.pov ? `<span class="scriv-pill scriv-pill-pov">POV: ${escHtml(d.meta.pov)}</span>` : ""}
          ${hasStoryTime ? `<span class="scriv-pill scriv-pill-time">🕒 ${escHtml(d.meta.story_time)}</span>` : ""}
          ${status ? `<span class="scriv-pill ${statusCls}">${escHtml(status)}</span>` : ""}
          ${openNotes ? `<button class="scriv-pill scriv-pill-notes scriv-card-notes" data-path="${escHtml(d.path)}" title="Open Margin Comments">💬 ${openNotes}</button>` : ""}
          ${d.spoilerLocked ? `<span class="scriv-pill scriv-pill-spoiler">🛡️ Spoiler</span>` : ""}
        </div>
        ${depWarnHtml}
        <div class="scriv-card-synopsis">${escHtml(d.excerpt)}</div>
        ${
          chars.length
            ? `<div class="scriv-chip-row">${chars.map((c) => `<span class="scriv-pill">👤 ${escHtml(c)}</span>`).join("")}</div>`
            : ""
        }
        <div class="scriv-card-meta-row">
          <span title="${escHtml(d.path)}">${escHtml(d.path)}</span>
          <span>${d.wordCount.toLocaleString()}w · ${escHtml(formatReadingTime(d.wordCount))}</span>
        </div>
        <div class="scriv-card-actions">
          <div class="scriv-card-actions-group">
            ${
              allowReorder
                ? `
              <button class="btn btn-xs scriv-card-left" data-idx="${idx}" ${idx === 0 ? "disabled" : ""} title="Move left">←</button>
              <button class="btn btn-xs scriv-card-right" data-idx="${idx}" ${idx === totalCount - 1 ? "disabled" : ""} title="Move right">→</button>
            `
                : `<span class="scriv-doc-path">${corkboardOrder === "story_time" ? (d.meta?.story_time ? "Chronological" : "Telling order") : "POV Rail"}</span>`
            }
          </div>
          <div class="scriv-card-actions-group">
            <button class="btn btn-xs scriv-card-open" data-path="${escHtml(d.path)}">Open</button>
            ${
              mounted
                ? `<button class="btn btn-xs btn-danger scriv-card-evict" data-bid="${escHtml(brick.id)}">Evict</button>`
                : `<button class="btn btn-xs btn-accent scriv-card-mount" data-path="${escHtml(d.path)}">Mount T1</button>`
            }
          </div>
        </div>
      </div>
    `;
  }

  function renderCorkboard() {
    const host = container.querySelector("#scriv-corkboard-host");
    const groupSel = container.querySelector("#scriv-cork-group");
    const statsEl = container.querySelector("#scriv-cork-stats");
    const hintEl = container.querySelector("#scriv-cork-hint");
    if (!host || !groupSel) return;
    const st = sdk.getState();

    container.querySelectorAll("[data-cork-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.corkMode === corkboardMode);
    });
    container.querySelectorAll("[data-cork-order]").forEach((b) => {
      b.classList.toggle("active", b.dataset.corkOrder === corkboardOrder);
    });

    const folders = Array.from(new Set(manuscriptDocs.map((d) => d.folder))).sort();
    const options = [
      `<option value="__all__" ${corkboardGroup === "__all__" ? "selected" : ""}>All Manuscript Scenes (${manuscriptDocs.length})</option>`,
      ...folders.map(
        (f) => `<option value="${escHtml(f)}" ${corkboardGroup === f ? "selected" : ""}>📁 ${escHtml(f)}</option>`
      ),
    ];
    groupSel.innerHTML = options.join("");

    const parentId = currentParentIdForGroup(corkboardGroup);
    const groupDocs =
      corkboardGroup === "__all__"
        ? manuscriptDocs
        : manuscriptDocs.filter((d) => d.folder === corkboardGroup);
    const ordered = sortDocsByOrderMode(groupDocs, st, parentId, corkboardOrder);
    const depLint = computeDependencyLint(ordered);
    const totalWords = ordered.reduce((acc, d) => acc + (d.wordCount || 0), 0);
    if (statsEl) {
      statsEl.textContent = `${ordered.length} scenes · ${totalWords.toLocaleString()} words`;
    }
    const lintEl = container.querySelector("#scriv-cork-lint");
    if (lintEl) {
      if (depLint.totalViolations > 0) {
        lintEl.textContent = `⚠️ ${depLint.totalViolations} setup order warning${depLint.totalViolations === 1 ? "" : "s"}`;
        lintEl.classList.remove("scriv-hidden");
      } else {
        lintEl.textContent = "";
        lintEl.classList.add("scriv-hidden");
      }
    }

    const allowReorder = corkboardMode === "grid" && corkboardOrder === "telling";
    if (hintEl) {
      if (corkboardMode === "swimlanes") {
        hintEl.textContent = "Grouped by POV · click ⚡ Mount Thread to mount a character's arc as T1";
      } else if (corkboardOrder === "story_time") {
        hintEl.textContent = "Chronological story_time view · switch to Telling Order to drag-reorder";
      } else {
        hintEl.textContent = "Drag cards or use ← / → to reorder chapters & scenes";
      }
    }

    if (!ordered.length) {
      host.innerHTML = `
        <div class="scriv-empty-card">
          <h3>🗂 Cards Ready</h3>
          <p>No Markdown scenes found in this group. Add <code>.md</code> scenes (with YAML <code>synopsis</code>, <code>pov</code>, <code>story_time</code>, and <code>status</code>) to arrange them here.</p>
        </div>
      `;
      return;
    }

    if (corkboardMode === "swimlanes") {
      const povGroups = new Map(); // pov -> docs[]
      const unassigned = [];
      for (const d of ordered) {
        const pov = String(d.meta?.pov || "").trim();
        if (!pov) {
          unassigned.push(d);
        } else {
          if (!povGroups.has(pov)) povGroups.set(pov, []);
          povGroups.get(pov).push(d);
        }
      }
      const rails = [];
      let colorIdx = 0;
      for (const [pov, items] of povGroups.entries()) {
        const railWords = items.reduce((a, x) => a + (x.wordCount || 0), 0);
        const railCls = `pov-rail-${colorIdx % 5}`;
        colorIdx += 1;
        rails.push(`
          <section class="scriv-pov-rail ${railCls}">
            <div class="scriv-pov-rail-hdr">
              <div class="scriv-pov-rail-title">
                <span>👤 ${escHtml(pov)}</span>
                <span class="scriv-pill">${items.length} scene${items.length === 1 ? "" : "s"} · ${railWords.toLocaleString()}w</span>
              </div>
              <button class="btn btn-xs btn-accent scriv-pov-mount-thread" data-pov="${escHtml(pov)}" title="Mount only ${escHtml(pov)}'s scenes onto the GPU KV bus as T1">
                ⚡ Mount Thread
              </button>
            </div>
            <div class="scriv-pov-rail-track">
              ${items.map((d, idx) => renderSceneCardHtml(d, idx, items.length, st, { allowReorder: false, violations: depLint.byPath.get(d.path) || [] })).join("")}
            </div>
          </section>
        `);
      }
      if (unassigned.length) {
        const uWords = unassigned.reduce((a, x) => a + (x.wordCount || 0), 0);
        rails.push(`
          <section class="scriv-pov-rail pov-rail-unassigned">
            <div class="scriv-pov-rail-hdr">
              <div class="scriv-pov-rail-title">
                <span>◌ Unassigned POV</span>
                <span class="scriv-pill">${unassigned.length} scene${unassigned.length === 1 ? "" : "s"} · ${uWords.toLocaleString()}w</span>
              </div>
              <button class="btn btn-xs scriv-pov-mount-thread" data-pov="__unassigned__" title="Mount unassigned scenes as T1">
                ⚡ Mount Thread
              </button>
            </div>
            <div class="scriv-pov-rail-track">
              ${unassigned.map((d, idx) => renderSceneCardHtml(d, idx, unassigned.length, st, { allowReorder: false, violations: depLint.byPath.get(d.path) || [] })).join("")}
            </div>
          </section>
        `);
      }
      host.innerHTML = `<div class="scriv-swimlanes-wrap">${rails.join("")}</div>`;

      host.querySelectorAll(".scriv-pov-mount-thread").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const targetPov = btn.dataset.pov;
          const targetDocs = targetPov === "__unassigned__" ? unassigned : (povGroups.get(targetPov) || []);
          let mounted = 0;
          for (const doc of targetDocs) {
            try {
              await sdk.kv.mountFile(doc.path, "T1");
              mounted += 1;
            } catch {
              // Respect Layer 1 guardrails if a scene is spoiler-locked
            }
          }
          await sdk.refreshState();
          renderCorkboard();
          const lbl = targetPov === "__unassigned__" ? "Unassigned" : targetPov;
          setStatus(`Mounted ${mounted}/${targetDocs.length} '${lbl}' POV scenes as T1`);
        });
      });
    } else {
      host.innerHTML = `
        <div class="scriv-corkboard-grid">
          ${ordered.map((d, idx) => renderSceneCardHtml(d, idx, ordered.length, st, { allowReorder, violations: depLint.byPath.get(d.path) || [] })).join("")}
        </div>
      `;

      if (allowReorder) {
        host.querySelectorAll(".scriv-card-left").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const i = Number(btn.dataset.idx);
            if (i <= 0) return;
            const next = [...ordered];
            [next[i - 1], next[i]] = [next[i], next[i - 1]];
            await persistSceneReorder(parentId, next);
          });
        });
        host.querySelectorAll(".scriv-card-right").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const i = Number(btn.dataset.idx);
            if (i >= ordered.length - 1) return;
            const next = [...ordered];
            [next[i], next[i + 1]] = [next[i + 1], next[i]];
            await persistSceneReorder(parentId, next);
          });
        });
        host.querySelectorAll(".scriv-index-card").forEach((card) => {
          card.addEventListener("dragstart", (ev) => {
            dragCardId = card.dataset.cardId;
            card.classList.add("dragging");
            ev.dataTransfer?.setData("text/plain", dragCardId);
          });
          card.addEventListener("dragend", () => {
            dragCardId = null;
            host.querySelectorAll(".scriv-index-card").forEach((c) => c.classList.remove("dragging", "drag-over"));
          });
          card.addEventListener("dragover", (ev) => {
            ev.preventDefault();
            if (dragCardId && card.dataset.cardId !== dragCardId) {
              card.classList.add("drag-over");
            }
          });
          card.addEventListener("dragleave", () => card.classList.remove("drag-over"));
          card.addEventListener("drop", async (ev) => {
            ev.preventDefault();
            card.classList.remove("drag-over");
            const fromId = dragCardId || ev.dataTransfer?.getData("text/plain");
            const toId = card.dataset.cardId;
            if (!fromId || !toId || fromId === toId) return;
            const fromIdx = ordered.findIndex((d) => d.entityId === fromId);
            const toIdx = ordered.findIndex((d) => d.entityId === toId);
            if (fromIdx < 0 || toIdx < 0) return;
            const next = [...ordered];
            const [moved] = next.splice(fromIdx, 1);
            next.splice(toIdx, 0, moved);
            await persistSceneReorder(parentId, next);
          });
        });
      }
    }

    // Shared card action handlers (Linear Grid + POV Swimlanes)
    host.querySelectorAll(".scriv-card-open").forEach((btn) => {
      btn.addEventListener("click", () => {
        proseMode = "single";
        sdk.ui.openTab("binder");
        openScene(btn.dataset.path);
      });
    });
    host.querySelectorAll(".scriv-card-notes").forEach((btn) => {
      btn.addEventListener("click", () => {
        proseMode = "single";
        sdk.ui.openTab("binder");
        openScene(btn.dataset.path, { openCommentsTab: true });
      });
    });
    host.querySelectorAll(".scriv-card-mount").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await sdk.kv.mountFile(btn.dataset.path, "T1");
          await sdk.refreshState();
          renderCorkboard();
        } catch (err) {
          setStatus(`Mount blocked: ${err.message}`);
        }
      });
    });
    host.querySelectorAll(".scriv-card-evict").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.evict(btn.dataset.bid);
        await sdk.refreshState();
        renderCorkboard();
      });
    });
  }

  // -------------------------------------------------------------------------
  // Tab 3: Table (Sortable Outliner Tree-Spreadsheet)
  // -------------------------------------------------------------------------

  function compareOutlinerDocs(a, b, st, tellingIdxMap) {
    const dir = outlinerSortDir === "desc" ? -1 : 1;
    const tierRank = (p) => {
      const br = findBrickForPath(st, p);
      if (!br) return 99;
      return ({ T2: 0, T1: 1, T0: 2, T3: 3, T4: 4 })[br.tier] ?? 50;
    };
    let cmp = 0;
    if (outlinerSortKey === "order") {
      cmp = (tellingIdxMap.get(a.path) ?? 0) - (tellingIdxMap.get(b.path) ?? 0);
    } else if (outlinerSortKey === "title") {
      cmp = String(a.title || a.name).localeCompare(String(b.title || b.name));
    } else if (outlinerSortKey === "pov") {
      cmp = String(a.meta?.pov || "zzz").localeCompare(String(b.meta?.pov || "zzz"));
    } else if (outlinerSortKey === "story_time") {
      cmp = compareStoryTime(a.meta?.story_time, b.meta?.story_time);
    } else if (outlinerSortKey === "status") {
      cmp = String(a.meta?.status || "zzz").localeCompare(String(b.meta?.status || "zzz"));
    } else if (outlinerSortKey === "words") {
      cmp = (a.wordCount || 0) - (b.wordCount || 0);
    } else if (outlinerSortKey === "tier") {
      cmp = tierRank(a.path) - tierRank(b.path);
    }
    if (cmp === 0) {
      cmp = (tellingIdxMap.get(a.path) ?? 0) - (tellingIdxMap.get(b.path) ?? 0);
    }
    return cmp * dir;
  }

  function renderOutliner() {
    const host = container.querySelector("#scriv-outliner-host");
    const statsEl = container.querySelector("#scriv-outliner-stats");
    const sortSel = container.querySelector("#scriv-outliner-sort");
    const dirBtn = container.querySelector("#scriv-outliner-dir");
    const grpBtn = container.querySelector("#scriv-outliner-group-toggle");
    if (!host) return;
    const st = sdk.getState();

    if (sortSel && sortSel.value !== outlinerSortKey) sortSel.value = outlinerSortKey;
    if (dirBtn) dirBtn.textContent = outlinerSortDir === "asc" ? "↑ Asc" : "↓ Desc";
    if (grpBtn) {
      grpBtn.textContent = outlinerGroupByFolder ? "📁 Grouped" : "≡ Flat";
      grpBtn.classList.toggle("btn-accent", outlinerGroupByFolder);
    }

    const q = outlinerFilter.trim().toLowerCase();
    const baseTelling = sortDocsByContainsOrder(manuscriptDocs, st, "manuscript_root");
    const tellingIdxMap = new Map();
    baseTelling.forEach((d, idx) => tellingIdxMap.set(d.path, idx));

    const filtered = baseTelling.filter((d) => {
      if (!q) return true;
      return (
        d.path.toLowerCase().includes(q) ||
        String(d.title || "").toLowerCase().includes(q) ||
        String(d.meta?.pov || "").toLowerCase().includes(q) ||
        String(d.meta?.status || "").toLowerCase().includes(q) ||
        String(d.meta?.synopsis || "").toLowerCase().includes(q) ||
        String(d.meta?.story_time || "").toLowerCase().includes(q)
      );
    });

    const totalWords = filtered.reduce((acc, d) => acc + (d.wordCount || 0), 0);
    if (statsEl) {
      statsEl.textContent = `${filtered.length} scenes · ${totalWords.toLocaleString()} words`;
    }

    if (!filtered.length) {
      host.innerHTML = `<div class="scriv-doc-path" style="padding:16px;">No matching scenes found.</div>`;
      return;
    }

    const renderRow = (d, depViolations = []) => {
      const brick = findBrickForPath(st, d.path);
      const tier = brick ? brick.tier : "";
      const mounted = Boolean(brick && brick.tier !== "T4");
      const status = d.meta?.status ? String(d.meta.status).toLowerCase() : "";
      const statusCls = status === "final" ? "scriv-pill-final" : (status === "revised" ? "scriv-pill-revised" : "scriv-pill-draft");
      const hasTime = d.meta?.story_time !== undefined && String(d.meta.story_time).trim() !== "";
      const cInfo = commentCountsByPath.get(d.path);
      const openNotes = cInfo?.open || 0;
      const totalNotes = cInfo?.total || 0;
      const depTitle = depViolations.length
        ? depViolations.map((v) => `Setup Order: needs #${v.prereqIdx} ${v.prereqTitle} first (${v.prereqPath})`).join("; ")
        : "";

      return `
        <tr class="scriv-outliner-row" data-row-path="${escHtml(d.path)}">
          <td class="scriv-outliner-title-cell">
            <div class="scriv-outliner-title">
              ${d.spoilerLocked ? "🛡️" : ""}
              ${depViolations.length ? `<span class="scriv-pill scriv-pill-warn" title="${escHtml(depTitle)}">⚠️</span>` : ""}
              <span>${escHtml(d.title || d.name)}</span>
              ${unsavedDot(d.path)}
              ${d.meta?.chapter ? `<span class="scriv-pill">Ch.${escHtml(d.meta.chapter)}</span>` : ""}
            </div>
            <div class="scriv-outliner-syn" title="${escHtml(d.excerpt)}">${escHtml(d.excerpt)}</div>
          </td>
          <td>${d.meta?.pov ? `<span class="scriv-pill scriv-pill-pov">${escHtml(d.meta.pov)}</span>` : `<span class="scriv-doc-path">—</span>`}</td>
          <td>${hasTime ? `<span class="scriv-pill scriv-pill-time">🕒 ${escHtml(d.meta.story_time)}</span>` : `<span class="scriv-doc-path">—</span>`}</td>
          <td>${status ? `<span class="scriv-pill ${statusCls}">${escHtml(status)}</span>` : `<span class="scriv-doc-path">—</span>`}</td>
          <td class="scriv-num-cell">${d.wordCount.toLocaleString()}</td>
          <td>
            ${
              totalNotes > 0
                ? `<button class="scriv-pill scriv-pill-notes scriv-outliner-notes" data-path="${escHtml(d.path)}" title="${openNotes} open / ${totalNotes} total comments">💬 ${openNotes || totalNotes}</button>`
                : `<span class="scriv-doc-path">—</span>`
            }
          </td>
          <td><span class="scriv-tier-badge ${escHtml(tier)}">${tier || "—"}</span></td>
          <td>
            <div class="scriv-card-actions-group">
              <button class="btn btn-xs scriv-outliner-open" data-path="${escHtml(d.path)}">Open</button>
              ${
                mounted
                  ? `<button class="btn btn-xs btn-danger scriv-outliner-evict" data-bid="${escHtml(brick.id)}">Evict</button>`
                  : `<button class="btn btn-xs btn-accent scriv-outliner-mount" data-path="${escHtml(d.path)}">Mount T1</button>`
              }
            </div>
          </td>
        </tr>
      `;
    };

    const bodyRows = [];
    const displayedDocs = [];
    const groupedEntries = [];
    if (outlinerGroupByFolder) {
      const groups = new Map();
      for (const d of filtered) {
        if (!groups.has(d.folder)) groups.set(d.folder, []);
        groups.get(d.folder).push(d);
      }
      for (const [folder, items] of groups.entries()) {
        const sortedItems = [...items].sort((a, b) => compareOutlinerDocs(a, b, st, tellingIdxMap));
        groupedEntries.push([folder, sortedItems]);
        displayedDocs.push(...sortedItems);
      }
    } else {
      displayedDocs.push(...[...filtered].sort((a, b) => compareOutlinerDocs(a, b, st, tellingIdxMap)));
    }

    const outlinerLint = computeDependencyLint(displayedDocs);
    const outLintEl = container.querySelector("#scriv-outliner-lint");
    if (outLintEl) {
      if (outlinerLint.totalViolations > 0) {
        outLintEl.textContent = `⚠️ ${outlinerLint.totalViolations} setup order warning${outlinerLint.totalViolations === 1 ? "" : "s"}`;
        outLintEl.classList.remove("scriv-hidden");
      } else {
        outLintEl.textContent = "";
        outLintEl.classList.add("scriv-hidden");
      }
    }

    if (outlinerGroupByFolder) {
      for (const [folder, sortedItems] of groupedEntries) {
        const grpWords = sortedItems.reduce((acc, x) => acc + (x.wordCount || 0), 0);
        bodyRows.push(`
          <tr class="scriv-outliner-group-row">
            <td colspan="8">📁 ${escHtml(folder)} · ${sortedItems.length} scene${sortedItems.length === 1 ? "" : "s"} · ${grpWords.toLocaleString()} words</td>
          </tr>
        `);
        for (const d of sortedItems) bodyRows.push(renderRow(d, outlinerLint.byPath.get(d.path) || []));
      }
    } else {
      for (const d of displayedDocs) bodyRows.push(renderRow(d, outlinerLint.byPath.get(d.path) || []));
    }

    const thSort = (key, label) => {
      const active = outlinerSortKey === key;
      const arrow = active ? (outlinerSortDir === "asc" ? " ↑" : " ↓") : "";
      return `<th class="sortable ${active ? "active-sort" : ""}" data-sort-col="${key}">${label}${arrow}</th>`;
    };

    host.innerHTML = `
      <table class="scriv-outliner-table">
        <thead>
          <tr>
            ${thSort("title", "Title & Synopsis")}
            ${thSort("pov", "POV")}
            ${thSort("story_time", "Story Time")}
            ${thSort("status", "Status")}
            ${thSort("words", "Words")}
            <th>Notes</th>
            ${thSort("tier", "KV Tier")}
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          ${bodyRows.join("")}
        </tbody>
      </table>
    `;

    host.querySelectorAll("th[data-sort-col]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sortCol;
        if (outlinerSortKey === col) {
          outlinerSortDir = outlinerSortDir === "asc" ? "desc" : "asc";
        } else {
          outlinerSortKey = col;
          outlinerSortDir = col === "words" ? "desc" : "asc";
        }
        renderOutliner();
      });
    });

    host.querySelectorAll(".scriv-outliner-open").forEach((btn) => {
      btn.addEventListener("click", () => {
        proseMode = "single";
        sdk.ui.openTab("binder");
        openScene(btn.dataset.path);
      });
    });
    host.querySelectorAll(".scriv-outliner-notes").forEach((btn) => {
      btn.addEventListener("click", () => {
        proseMode = "single";
        sdk.ui.openTab("binder");
        openScene(btn.dataset.path, { openCommentsTab: true });
      });
    });
    host.querySelectorAll(".scriv-outliner-mount").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await sdk.kv.mountFile(btn.dataset.path, "T1");
          await sdk.refreshState();
          renderOutliner();
        } catch (err) {
          setStatus(`Mount blocked: ${err.message}`);
        }
      });
    });
    host.querySelectorAll(".scriv-outliner-evict").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.evict(btn.dataset.bid);
        await sdk.refreshState();
        renderOutliner();
      });
    });
  }

  // -------------------------------------------------------------------------
  // Inline Typeset Preview
  // -------------------------------------------------------------------------

  function renderTypesetPreview() {
    if (!typesetFrame) return;
    const titleEl = container.querySelector("#scriv-typeset-title");
    const metaEl = container.querySelector("#scriv-typeset-meta");
    const raw = currentScene ? textarea.value || "" : "";
    const { body } = parseFrontmatter(raw);
    const words = countWords(body);
    const pages = Math.max(1, Math.ceil(words / 275));

    if (titleEl) {
      titleEl.textContent = currentScene ? `✒ ${currentScene.path}` : "✒ Typeset Book Preview";
    }
    if (metaEl) {
      metaEl.textContent = currentScene
        ? `${words.toLocaleString()} words · ${formatReadingTime(words)} · ≈ ${pages}p`
        : "No scene open";
    }
    typesetFrame.srcdoc = renderTypesetHtml(raw, currentScene?.path || "", {
      theme: getCurrentStudioTheme(),
      fontSize: typesetFontSize,
      dropCap: typesetDropCap,
    });
  }

  // -------------------------------------------------------------------------
  // Tab 4: Lore & Spoiler Shield + Human Knowledge-Horizon Control
  // -------------------------------------------------------------------------

  async function loadGuardrails() {
    try {
      guardrailsData = await sdk.guardrails.get();
    } catch {
      guardrailsData = null;
    }
  }

  function buildLoreDirectory(st) {
    const entries = new Map();

    const ensure = (key, init) => {
      if (!entries.has(key)) {
        entries.set(key, { ...init, linkedScenes: new Set(init.linkedScenes || []), headings: [...(init.headings || [])] });
      }
      return entries.get(key);
    };

    for (const d of manuscriptDocs) {
      const lowPath = d.path.toLowerCase();
      const isCharFile = /^(characters|cast)\//.test(lowPath) || /^lore\/.*(char|hero|elena|mara)/.test(lowPath);
      const isLocFile = /^(locations|places|world)\//.test(lowPath);
      const isLoreFile = lowPath.startsWith("lore/");

      if (isCharFile || isLocFile || isLoreFile) {
        const kind = isLocFile ? "location" : "character";
        const key = `${kind}:${d.name.replace(/\.[^.]+$/, "").toLowerCase()}`;
        const rec = ensure(key, {
          id: d.entityId,
          name: d.title || d.name.replace(/\.[^.]+$/, ""),
          kind,
          summary: d.excerpt,
          path: d.path,
          entityId: d.entityId,
          headings: d.headings.slice(0, 4).map((h) => h.text),
        });
        rec.path = d.path;
        rec.entityId = d.entityId;
        if (d.excerpt) rec.summary = d.excerpt;
      } else {
        ensure(`scene:${d.path}`, {
          id: d.entityId,
          name: d.title || d.name,
          kind: "scene",
          summary: d.excerpt,
          path: d.path,
          entityId: d.entityId,
          headings: d.headings.slice(0, 4).map((h) => h.text),
        });
      }

      const charList = [];
      if (d.meta?.pov) charList.push(String(d.meta.pov));
      if (Array.isArray(d.meta?.characters)) {
        for (const c of d.meta.characters) charList.push(String(c));
      }
      for (const cname of charList) {
        const clean = cname.trim();
        if (!clean) continue;
        const cKey = `character:${clean.toLowerCase()}`;
        const firstKey = `character:${clean.toLowerCase().split(/\s+/)[0]}`;
        const targetKey = entries.has(cKey) ? cKey : (entries.has(firstKey) ? firstKey : cKey);
        const rec = ensure(targetKey, {
          id: slugifyId("char", clean),
          name: clean,
          kind: "character",
          summary: `Appears in manuscript scenes.`,
          path: null,
          entityId: null,
        });
        rec.linkedScenes.add(d.path);
      }

      if (d.meta?.location) {
        const loc = String(d.meta.location).trim();
        if (loc) {
          const lKey = `location:${loc.toLowerCase()}`;
          const rec = ensure(lKey, {
            id: slugifyId("loc", loc),
            name: loc,
            kind: "location",
            summary: `Setting referenced in frontmatter.`,
            path: null,
            entityId: null,
          });
          rec.linkedScenes.add(d.path);
        }
      }
    }

    if (st?.entities) {
      for (const ent of Object.values(st.entities)) {
        if (ent.id === "manuscript_root" || String(ent.id || "").startsWith("folder:") || ent.meta?.synthetic) continue;
        if (!["character", "location", "arc", "chapter"].includes(ent.kind)) continue;
        const kind = ent.kind === "character" ? "character" : (ent.kind === "location" ? "location" : "scene");
        const key = `${kind}:${String(ent.title || ent.id).toLowerCase()}`;
        const rec = ensure(key, {
          id: ent.id,
          name: ent.title || ent.id,
          kind,
          summary: ent.meta?.synopsis || ent.content?.slice(0, 140) || `${ent.kind} graph entity`,
          path: ent.uri?.startsWith("file://") ? ent.uri.slice(7) : null,
          entityId: ent.id,
        });
        rec.entityId = ent.id;
      }
      for (const e of st.edges || []) {
        if (!["appears_in", "located_in", "set_in"].includes(e.rel)) continue;
        const a = st.entities[e.from];
        const b = st.entities[e.to];
        if (!a || !b) continue;
        for (const rec of entries.values()) {
          if (rec.entityId === e.from && b.uri?.startsWith("file://")) rec.linkedScenes.add(b.uri.slice(7));
          if (rec.entityId === e.to && a.uri?.startsWith("file://")) rec.linkedScenes.add(a.uri.slice(7));
        }
      }
    }

    return Array.from(entries.values());
  }

  async function runLoreMemSearch(rawQuery, currentHorizon) {
    loreMemQuery = String(rawQuery || "").trim();
    if (!loreMemQuery) {
      loreMemResult = null;
      loreMemError = null;
      renderLoreMemSearchCard(sdk.getState(), currentHorizon);
      return;
    }
    loreMemLoading = true;
    loreMemError = null;
    renderLoreMemSearchCard(sdk.getState(), currentHorizon);
    try {
      const opts = { query: loreMemQuery, scope: "all", hops: 1, topK: 8 };
      if (loreMemHorizonSafe && currentHorizon !== null && currentHorizon !== undefined) {
        opts.actor = "agent";
        opts.horizonRank = Number(currentHorizon);
      }
      loreMemResult = await sdk.mem.search(opts);
    } catch (err) {
      loreMemError = err?.message || "Hybrid mem.search failed";
      loreMemResult = null;
    } finally {
      loreMemLoading = false;
      renderLoreMemSearchCard(sdk.getState(), currentHorizon);
    }
  }

  function renderLoreMemSearchCard(st, currentHorizon) {
    const host = container.querySelector("#scriv-lore-mem-host");
    if (!host) return;
    const hr = st?.headroomStaged || { items: [], count: 0, total_est_kv_ram_mib: 0, mem_available_gib: null, headroom_floor_gib: null };
    const stagedItems = Array.isArray(hr.items) ? hr.items : [];
    const stagedSet = new Set(stagedItems.map((i) => i.path));
    const horizonActive = loreMemHorizonSafe && currentHorizon !== null && currentHorizon !== undefined;
    const horizonBadge = horizonActive
      ? `<span class="scriv-pill scriv-pill-horizon">🛡️ Horizon-Safe ≤ Rank ${escHtml(currentHorizon)}</span>`
      : `<span class="scriv-pill">Author Full View</span>`;

    let resultsHtml = `<div class="scriv-doc-path">Search scenes, characters, and 1-hop linked lore sheets via <code>mem.search</code>. Stage reference files in RAM Headroom with <strong>0 active GPU attention tokens</strong>.</div>`;
    if (loreMemLoading) {
      resultsHtml = `<div class="scriv-doc-path">Running Exact + 5-arg FTS5 BM25 + 1-hop PPR search…</div>`;
    } else if (loreMemError) {
      resultsHtml = `<div class="scriv-doc-path scriv-mem-err">${escHtml(loreMemError)}</div>`;
    } else if (loreMemResult) {
      const hits = Array.isArray(loreMemResult.hits) ? loreMemResult.hits : [];
      if (!hits.length) {
        resultsHtml = `<div class="scriv-doc-path">No visible matches for <code>${escHtml(loreMemResult.query || "")}</code>${horizonActive ? ` within ≤ Rank ${escHtml(currentHorizon)}` : ""}.</div>`;
      } else {
        resultsHtml = `<div class="scriv-mem-hits">${hits
          .map((h) => {
            const parts = h.rrf_breakdown || {};
            const isStaged = stagedSet.has(h.path);
            const chans = [
              parts.exact ? "Exact" : "",
              parts.fts5 ? "FTS5" : "",
              parts.ppr_graph ? "1-hop PPR" : "",
            ].filter(Boolean).join(" · ");
            return `
              <div class="scriv-mem-row">
                <div class="scriv-mem-row-top">
                  <div class="scriv-card-actions-group">
                    <strong>${escHtml(h.path)}</strong>
                    <span class="scriv-pill">L${escHtml(h.line_start)}–${escHtml(h.line_end)}</span>
                    ${chans ? `<span class="scriv-pill">${escHtml(chans)}</span>` : ""}
                  </div>
                  <div class="scriv-card-actions-group">
                    <button class="btn btn-xs" data-chr-mem-stage="${escHtml(h.path)}" data-chr-mem-score="${escHtml(h.score)}" ${isStaged ? "disabled" : ""} title="Stage into calm RAM Headroom (0 active GPU attention tokens)">${isStaged ? "✓ In RAM" : "📥 Stage RAM (0 Attn)"}</button>
                    <button class="btn btn-xs btn-accent" data-chr-mem-open="${escHtml(h.path)}" title="Open in Manuscript Binder">Open</button>
                  </div>
                </div>
                <div class="scriv-mem-snippet">${escHtml(h.snippet || "")}</div>
              </div>
            `;
          })
          .join("")}</div>`;
      }
    }

    const headroomHtml = stagedItems.length
      ? `<div class="scriv-mem-headroom">
          <div class="scriv-mem-headroom-hdr">
            <span><strong>Staged in RAM Headroom</strong> (${stagedItems.length} · 0 Active GPU Tokens · Est ${escHtml(hr.total_est_kv_ram_mib ?? 0)} MiB)</span>
            <span class="scriv-doc-path">${hr.mem_available_gib != null ? `MemAvailable: ${escHtml(hr.mem_available_gib)} GiB` : hr.headroom_floor_gib != null ? `Floor ≥ ${escHtml(hr.headroom_floor_gib)} GiB` : "Floor not reported"}</span>
          </div>
          <div class="scriv-mem-hits">${stagedItems
            .map((it) => `
              <div class="scriv-mem-row">
                <div class="scriv-mem-row-top">
                  <div class="scriv-card-actions-group">
                    <strong>${escHtml(it.path)}</strong>
                    <span class="scriv-pill">0 Attn Tokens · ~${Number(it.est_tokens || 0).toLocaleString()} tok</span>
                  </div>
                  <div class="scriv-card-actions-group">
                    <button class="btn btn-xs btn-accent" data-chr-hr-promote="${escHtml(it.path)}" title="Promote from RAM Headroom onto active T1 KV bus (Undoable)">⚡ Promote T1</button>
                    <button class="btn btn-xs btn-danger" data-chr-hr-dismiss="${escHtml(it.path)}" title="Dismiss from RAM Headroom">✕</button>
                  </div>
                </div>
              </div>
            `)
            .join("")}</div>
        </div>`
      : `<div class="scriv-doc-path">RAM Headroom Queue: <strong>0 staged</strong> (0 active GPU attention tokens · does not distract &lt;think&gt;).</div>`;

    host.innerHTML = `
      <div class="scriv-mem-card">
        <div class="scriv-shield-hdr">
          <span class="scriv-shield-title">🔍 Horizon-Safe Manuscript &amp; Lore Search (<code>mem.search</code>)</span>
          <div class="scriv-card-actions-group">
            ${horizonBadge}
            <label class="scriv-mem-toggle" title="When checked, mem.search runs through the agent Knowledge Horizon filter so future chapters &amp; spoilers cannot appear">
              <input id="scriv-mem-horizon-chk" type="checkbox" ${loreMemHorizonSafe ? "checked" : ""} />
              <span>Respect Horizon</span>
            </label>
          </div>
        </div>
        <div class="scriv-shield-form">
          <input id="scriv-mem-input" class="scriv-fm-input scriv-mem-input" value="${escHtml(loreMemQuery)}" placeholder="Search scenes, characters, clues, or 1-hop lore links…" />
          <button id="scriv-mem-run" class="btn btn-xs btn-accent">▶ Search</button>
        </div>
        ${resultsHtml}
        ${headroomHtml}
      </div>
    `;

    host.querySelector("#scriv-mem-horizon-chk")?.addEventListener("change", (ev) => {
      loreMemHorizonSafe = Boolean(ev.target.checked);
      if (loreMemQuery) runLoreMemSearch(loreMemQuery, currentHorizon);
      else renderLoreMemSearchCard(sdk.getState(), currentHorizon);
    });
    host.querySelector("#scriv-mem-run")?.addEventListener("click", () => {
      const q = host.querySelector("#scriv-mem-input")?.value || "";
      runLoreMemSearch(q, currentHorizon);
    });
    host.querySelector("#scriv-mem-input")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        runLoreMemSearch(ev.target.value, currentHorizon);
      }
    });
    host.querySelectorAll("[data-chr-mem-open]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = btn.dataset.chrMemOpen;
        if (!p) return;
        sdk.ui.openTab("binder");
        openScene(p);
      });
    });
    host.querySelectorAll("[data-chr-mem-stage]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.chrMemStage;
        if (!p) return;
        try {
          await sdk.mem.stage({
            path: p,
            reason: `Chronicler mem.search("${loreMemQuery}")`,
            score: btn.dataset.chrMemScore ? Number(btn.dataset.chrMemScore) : null,
          });
          await sdk.refreshState();
          renderLoreMemSearchCard(sdk.getState(), currentHorizon);
          sdk.ui.emitLocal("toast", { message: `Staged ${p} in RAM Headroom (0 active GPU tokens)` });
        } catch (err) {
          setStatus(`Stage failed: ${err.message}`);
        }
      });
    });
    host.querySelectorAll("[data-chr-hr-promote]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.chrHrPromote;
        if (!p) return;
        try {
          await sdk.mem.promote({ path: p, tier: "T1" });
          await sdk.refreshState();
          renderLoreMemSearchCard(sdk.getState(), currentHorizon);
          sdk.ui.emitLocal("toast", { message: `Promoted ${p} → active T1 KV bus (Undo ready)` });
        } catch (err) {
          setStatus(`Promote failed: ${err.message}`);
        }
      });
    });
    host.querySelectorAll("[data-chr-hr-dismiss]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.chrHrDismiss;
        if (!p) return;
        try {
          await sdk.mem.dismiss(p);
          await sdk.refreshState();
          renderLoreMemSearchCard(sdk.getState(), currentHorizon);
        } catch (err) {
          setStatus(`Dismiss failed: ${err.message}`);
        }
      });
    });
  }

  async function renderLoreTab() {
    const shieldHost = container.querySelector("#scriv-shield-host");
    const grid = container.querySelector("#scriv-lore-grid");
    const countEl = container.querySelector("#scriv-lore-count");
    if (!shieldHost || !grid) return;

    await loadGuardrails();
    const st = sdk.getState();
    const summary = guardrailsData?.summary || st?.guardrailsSummary || {};
    const policy = guardrailsData?.policy || {};
    const denyPatterns = summary.deny_patterns || ["notes/ending_spoilers/**"];
    const denyTags = summary.deny_tags || ["secret", "private", "spoiler_locked"];
    const lockedLenses = summary.lens_policy?.locked_lenses || [];
    const currentHorizon =
      policy.horizon_rank !== undefined ? policy.horizon_rank : (summary.horizon_rank ?? null);
    const defaultBlindRank =
      currentHorizon !== null && currentHorizon !== undefined
        ? Number(currentHorizon)
        : (() => {
            if (currentScene) {
              const { meta } = parseFrontmatter(textarea.value || "");
              const r = Number(meta.order_rank ?? meta.chapter);
              if (!Number.isNaN(r) && r > 0) return r;
            }
            return 2;
          })();

    shieldHost.innerHTML = `
      <div class="scriv-shield-card">
        <div class="scriv-shield-hdr">
          <span class="scriv-shield-title">🛡️ Layer 1 Spoiler-Shield Guardrails (Kernel-Enforced)</span>
          <span class="scriv-pill scriv-pill-spoiler">Zero Existence Oracle · Invisible to Agent</span>
        </div>

        <!-- Human-Only Knowledge Horizon Bar -->
        <div class="scriv-horizon-bar">
          <div class="scriv-horizon-row">
            <div class="scriv-card-actions-group">
              <strong>👁️ Human Knowledge Horizon</strong>
              <span class="scriv-pill ${currentHorizon !== null && currentHorizon !== undefined ? "scriv-pill-horizon" : ""}">
                ${currentHorizon !== null && currentHorizon !== undefined ? `🛡️ ≤ Rank ${escHtml(currentHorizon)} (Fail-Closed)` : "Off / Omniscient"}
              </span>
            </div>
            <span class="scriv-doc-path">Human-only · agents can never raise or inspect beyond horizon</span>
          </div>
          <div class="scriv-horizon-controls">
            <input
              id="scriv-horizon-input"
              class="scriv-fm-input scriv-horizon-num"
              type="number"
              min="0"
              step="1"
              value="${escHtml(currentHorizon !== null && currentHorizon !== undefined ? currentHorizon : defaultBlindRank)}"
              placeholder="Rank N"
              title="Ordered-prefix rank cap (scenes with rank > N or unpositioned lore hidden from agent)"
            />
            <button id="scriv-horizon-set" class="btn btn-xs btn-accent" title="Apply policy-wide agent horizon cap">Set Horizon</button>
            <button id="scriv-horizon-clear" class="btn btn-xs" ${currentHorizon === null || currentHorizon === undefined ? "disabled" : ""} title="Return policy horizon to Omniscient (Off)">Clear Horizon</button>
            <button id="scriv-spawn-blind-thread" class="btn btn-xs btn-emerald" title="Create an immutable blind-reader chat thread capped at ≤ Rank N with synopses stripped">
              👁️ Spawn Blind-Reader Thread (≤ Rank ${escHtml(defaultBlindRank)})
            </button>
          </div>
        </div>

        <div class="scriv-shield-lists">
          <div class="scriv-shield-box">
            <span class="scriv-shield-box-label">Locked Paths (Deny-Wins)</span>
            <div class="scriv-chip-row">
              ${denyPatterns.map((p) => `<span class="scriv-pill ${String(p).includes("spoiler") ? "scriv-pill-spoiler" : ""}">${escHtml(p)}</span>`).join("")}
            </div>
          </div>
          <div class="scriv-shield-box">
            <span class="scriv-shield-box-label">Locked Tags &amp; Lenses</span>
            <div class="scriv-chip-row">
              ${denyTags.map((t) => `<span class="scriv-pill scriv-pill-spoiler">#${escHtml(t)}</span>`).join("")}
              ${lockedLenses.map((l) => `<span class="scriv-pill">🔒 lens:${escHtml(l)}</span>`).join("")}
            </div>
          </div>
        </div>
        <div class="scriv-shield-form">
          <input id="scriv-shield-pattern" class="scriv-fm-input" style="flex:1;min-width:200px;" placeholder="Lock twist path or folder (e.g. notes/ending_spoilers/** or chapters/epilogue*.md)" />
          <button id="scriv-shield-add-btn" class="btn btn-xs btn-danger">🛡️ Lock Path from Agent</button>
          ${
            currentScene
              ? `<button id="scriv-shield-lock-cur" class="btn btn-xs">Lock Current File</button>`
              : ""
          }
        </div>
      </div>
    `;

    const horizonInput = shieldHost.querySelector("#scriv-horizon-input");
    const spawnBtn = shieldHost.querySelector("#scriv-spawn-blind-thread");
    horizonInput?.addEventListener("input", () => {
      const n = Number(horizonInput.value);
      if (spawnBtn && !Number.isNaN(n) && horizonInput.value.trim() !== "") {
        spawnBtn.textContent = `👁️ Spawn Blind-Reader Thread (≤ Rank ${Math.max(0, Math.floor(n))})`;
      }
    });

    shieldHost.querySelector("#scriv-horizon-set")?.addEventListener("click", async () => {
      const raw = horizonInput?.value?.trim();
      if (raw === "" || Number.isNaN(Number(raw))) {
        setStatus("Enter a valid integer rank (e.g. 2) to set the Knowledge Horizon.");
        return;
      }
      const rank = Math.max(0, Math.floor(Number(raw)));
      try {
        const g = await sdk.guardrails.get();
        const pol = { ...(g.policy || {}), horizon_rank: rank };
        await sdk.guardrails.update(pol);
        await sdk.refreshState();
        setStatus(`Knowledge Horizon locked to ≤ Rank ${rank} (fail-closed)`);
        sdk.ui.emitLocal("toast", { message: `Knowledge Horizon set to ≤ Rank ${rank}` });
        renderLoreTab();
      } catch (err) {
        setStatus(`Set Horizon error: ${err.message}`);
      }
    });

    shieldHost.querySelector("#scriv-horizon-clear")?.addEventListener("click", async () => {
      try {
        const g = await sdk.guardrails.get();
        const pol = { ...(g.policy || {}), horizon_rank: null };
        await sdk.guardrails.update(pol);
        await sdk.refreshState();
        setStatus("Knowledge Horizon cleared (Omniscient)");
        sdk.ui.emitLocal("toast", { message: "Knowledge Horizon cleared (Off / Omniscient)" });
        renderLoreTab();
      } catch (err) {
        setStatus(`Clear Horizon error: ${err.message}`);
      }
    });

    spawnBtn?.addEventListener("click", async () => {
      const raw = horizonInput?.value?.trim();
      const rank = raw !== "" && !Number.isNaN(Number(raw)) ? Math.max(0, Math.floor(Number(raw))) : defaultBlindRank;
      const intendedProject = st?.activeLens || null;
      try {
        const res = await sdk.chat.createThread({
          title: `Blind Reader (≤ Rank ${rank})`,
          projectId: intendedProject,
          horizonRank: rank,
          stripSummaries: true,
          select: true,
        });
        const thr = res?.thread || null;
        const missingProof = [];
        if (!thr || !String(thr.id || "").trim()) missingProof.push("thread_id");
        if (intendedProject && thr && (thr.project_id ?? thr.lens_id ?? null) !== intendedProject) {
          missingProof.push(`project_id=${intendedProject}`);
        }
        if (!thr || thr.horizon_rank !== rank) missingProof.push(`horizon_rank=${rank}`);
        if (!thr || thr.horizon_immutable !== true) missingProof.push("horizon_immutable=true");
        if (!thr || thr.strip_summaries !== true) missingProof.push("strip_summaries=true");
        if (missingProof.length) {
          const msg = `Blind Reader blocked — unverified protection proof: ${missingProof.join(", ")}`;
          setStatus(msg);
          sdk.ui.emitLocal("toast", { message: msg });
          return;
        }
        await sdk.refreshState();
        const title = thr.title || `Blind Reader (≤ Rank ${rank})`;
        setStatus(`Verified immutable thread '${title}' (id=${thr.id}, horizon ≤ ${thr.horizon_rank}, synopses stripped)`);
        sdk.ui.emitLocal("toast", { message: `Active chat switched to '${title}' (verified immutable horizon ≤ ${thr.horizon_rank})` });
      } catch (err) {
        setStatus(`Spawn Blind-Reader Thread failed: ${err.message}`);
      }
    });

    const lockPattern = async (pattern) => {
      const pat = String(pattern || "").trim();
      if (!pat) return;
      const g = await sdk.guardrails.get();
      const pol = g.policy || {};
      const existing = pol.rules || [];
      if (!existing.some((r) => r.pattern === pat && r.mode === "deny")) {
        pol.rules = [...existing, { pattern: pat, mode: "deny", reason: "Spoiler shield (Chronicler)" }];
        await sdk.guardrails.update(pol);
      }
      await sdk.refreshState();
      setStatus(`Spoiler-Shield locked '${pat}' from agent view & GPU KV`);
      renderLoreTab();
    };

    shieldHost.querySelector("#scriv-shield-add-btn")?.addEventListener("click", () => {
      const inp = shieldHost.querySelector("#scriv-shield-pattern");
      lockPattern(inp?.value).catch((err) => setStatus(err.message));
    });
    shieldHost.querySelector("#scriv-shield-lock-cur")?.addEventListener("click", () => {
      if (currentScene) lockPattern(currentScene.path).catch((err) => setStatus(err.message));
    });

    renderLoreMemSearchCard(st, currentHorizon);

    const allLore = buildLoreDirectory(st);
    const filtered = loreFilter === "all" ? allLore : allLore.filter((x) => x.kind === loreFilter);
    if (countEl) countEl.textContent = `${filtered.length} of ${allLore.length} lore entities`;

    if (!filtered.length) {
      grid.innerHTML = `<div class="scriv-doc-path">No lore entities extracted yet. Add YAML <code>pov</code> / <code>characters</code> / <code>location</code> frontmatter or <code>lore/*.md</code> files.</div>`;
      return;
    }

    grid.innerHTML = filtered
      .map((item) => {
        const brick = item.path ? findBrickForPath(st, item.path) : (st?.activeBricks || []).find((b) => b.id === item.entityId);
        const mounted = Boolean(brick && brick.tier !== "T4");
        const icon = item.kind === "character" ? "👤" : (item.kind === "location" ? "📍" : "📖");
        const scenes = Array.from(item.linkedScenes || []).slice(0, 5);
        return `
          <div class="scriv-lore-card">
            <div class="scriv-lore-card-top">
              <span class="scriv-lore-name">${icon} ${escHtml(item.name)}</span>
              <span class="scriv-pill">${escHtml(item.kind)}</span>
            </div>
            <div class="scriv-lore-summary">${escHtml(item.summary || "")}</div>
            ${
              item.headings?.length
                ? `<div class="scriv-chip-row">${item.headings.map((h) => `<span class="scriv-pill">${escHtml(h)}</span>`).join("")}</div>`
                : ""
            }
            ${
              scenes.length
                ? `<div class="scriv-lore-links">${scenes
                    .map((sp) => `<button class="btn btn-xs scriv-lore-open" data-path="${escHtml(sp)}">↗ ${escHtml(sp)}</button>`)
                    .join("")}</div>`
                : ""
            }
            <div class="scriv-card-actions">
              <span class="scriv-tier-badge ${brick ? escHtml(brick.tier) : ""}">${brick ? escHtml(brick.tier) : "unmounted"}</span>
              <div class="scriv-card-actions-group">
                ${item.path ? `<button class="btn btn-xs scriv-lore-open" data-path="${escHtml(item.path)}">Open</button>` : ""}
                ${
                  mounted
                    ? `<button class="btn btn-xs btn-danger scriv-lore-evict" data-bid="${escHtml(brick.id)}">Evict</button>`
                    : item.path || item.entityId
                      ? `<button class="btn btn-xs btn-accent scriv-lore-mount" data-path="${escHtml(item.path || "")}" data-eid="${escHtml(item.entityId || "")}">Mount T1</button>`
                      : scenes.length
                        ? `<button class="btn btn-xs btn-accent scriv-lore-mount" data-path="${escHtml(scenes[0])}" data-eid="">Mount Scene T1</button>`
                        : ""
                }
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    grid.querySelectorAll(".scriv-lore-open").forEach((b) => {
      b.addEventListener("click", () => {
        proseMode = "single";
        sdk.ui.openTab("binder");
        openScene(b.dataset.path);
      });
    });
    grid.querySelectorAll(".scriv-lore-mount").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          if (b.dataset.path) await sdk.kv.mountFile(b.dataset.path, "T1");
          else if (b.dataset.eid) await sdk.kv.mountEntity(b.dataset.eid, "T1");
          await sdk.refreshState();
          renderLoreTab();
        } catch (err) {
          setStatus(`Mount blocked: ${err.message}`);
        }
      });
    });
    grid.querySelectorAll(".scriv-lore-evict").forEach((b) => {
      b.addEventListener("click", () => {
        btnSafeEvict(b.dataset.bid).catch((err) => setStatus(`Evict error: ${err.message}`));
      });
    });
  }

  async function btnSafeEvict(bid) {
    if (!bid) return;
    await sdk.kv.evict(bid);
    await sdk.refreshState();
    renderLoreTab();
  }

  function switchPanel(tabId) {
    if (!VALID_VIEWS.has(tabId)) return;
    // Typeset compatibility: automatically opens Prose in Typeset Preview mode
    if (tabId === "typeset") {
      activeTab = "binder";
      proseMode = "typeset";
      container.querySelectorAll(".scriv-panel").forEach((p) => {
        p.classList.toggle("active", p.dataset.scrivPanel === "binder");
      });
      updateProseStageVisibility();
      return;
    }
    activeTab = tabId;
    container.querySelectorAll(".scriv-panel").forEach((p) => {
      p.classList.toggle("active", p.dataset.scrivPanel === tabId);
    });
    if (tabId === "binder") updateProseStageVisibility();
    if (tabId === "corkboard") renderCorkboard();
    if (tabId === "outliner") renderOutliner();
    if (tabId === "lore") renderLoreTab();
  }

  // -------------------------------------------------------------------------
  // Event Listeners
  // -------------------------------------------------------------------------

  container.querySelectorAll("[data-prose-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setProseMode(btn.dataset.proseMode).catch((err) => setStatus(err.message));
    });
  });

  container.querySelector("#scriv-btn-toggle-binder")?.addEventListener("click", () => {
    binderCollapsed = !binderCollapsed;
    container.querySelector("#scriv-manuscript-grid")?.classList.toggle("binder-collapsed", binderCollapsed);
  });

  container.querySelector("#scriv-btn-toggle-inspector")?.addEventListener("click", (ev) => {
    inspectorCollapsed = !inspectorCollapsed;
    container.querySelector("#scriv-inspector-strip")?.classList.toggle("collapsed", inspectorCollapsed);
    ev.target.textContent = inspectorCollapsed ? "▸" : "▾";
  });

  container.querySelectorAll(".scriv-insp-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (inspectorCollapsed) {
        inspectorCollapsed = false;
        container.querySelector("#scriv-inspector-strip")?.classList.remove("collapsed");
        const tog = container.querySelector("#scriv-btn-toggle-inspector");
        if (tog) tog.textContent = "▾";
      }
      setInspectorTab(btn.dataset.inspTab);
    });
  });

  container.querySelector("#scriv-btn-font")?.addEventListener("click", (ev) => {
    useSansFont = !useSansFont;
    textarea.classList.toggle("font-sans", useSansFont);
    container.querySelectorAll(".scriv-scriv-textarea").forEach((ta) => {
      ta.classList.toggle("font-sans", useSansFont);
    });
    ev.target.textContent = useSansFont ? "Aa Sans" : "Aa Serif";
  });

  container.querySelector("#scriv-btn-book-lens")?.addEventListener("click", () => {
    ensureAndActivateBookLens().catch((err) => setStatus(err.message));
  });

  container.querySelector("#scriv-btn-rescan")?.addEventListener("click", () => {
    scanManuscriptWorkspace(true);
  });

  container.querySelector("#scriv-binder-search")?.addEventListener("input", (ev) => {
    binderFilter = ev.target.value || "";
    renderBinderList();
  });

  container.querySelector("#scriv-btn-save")?.addEventListener("click", () => saveCurrentScene());

  container.querySelector("#scriv-scriv-group")?.addEventListener("change", (ev) => {
    scriveningsGroup = ev.target.value || "__all__";
    loadScriveningsGroup({ preserveDirty: true });
  });
  container.querySelector("#scriv-scriv-reload")?.addEventListener("click", () => {
    loadScriveningsGroup({ preserveDirty: false });
  });
  container.querySelector("#scriv-scriv-save-all")?.addEventListener("click", () => {
    saveScriveningsAll();
  });

  container.querySelector("#scriv-btn-hot-t2")?.addEventListener("click", async () => {
    if (!currentScene) return;
    try {
      await sdk.kv.promoteHot(currentScene.path, true);
      await sdk.refreshState();
      setStatus(`Promoted ${currentScene.path} to Hot T2`);
    } catch (err) {
      setStatus(`Hot T2 blocked: ${err.message}`);
    }
  });

  async function splitCurrentScene() {
    if (proseMode !== "single" || !currentScene) {
      setStatus("Open a single scene first to split at cursor.");
      return { ok: false, error: "No scene open" };
    }
    const selStart = textarea.selectionStart ?? 0;
    const selEnd = textarea.selectionEnd ?? selStart;
    let newTitle = null;
    if (selEnd > selStart) {
      const selected = (textarea.value || "").slice(selStart, selEnd).replace(/\s+/g, " ").trim();
      if (selected) {
        newTitle = selected.slice(0, 80);
      }
    }
    if (textarea.value !== currentScene.originalContent) {
      const saved = await saveCurrentScene();
      if (!saved?.ok) return saved;
    }
    setStatus(`Splitting ${currentScene.path} at offset ${selStart}…`);
    try {
      const res = await sdk.files.split({
        path: currentScene.path,
        splitOffset: selStart,
        newTitle,
        expectedHash: currentScene.contentHash || null,
      });
      docMetaCache.delete(currentScene.path);
      if (res?.part2?.path) docMetaCache.delete(res.part2.path);
      await sdk.refreshState();
      await scanManuscriptWorkspace(true);
      await openScene(res.part1?.path || currentScene.path);
      renderBinderList();
      if (activeTab === "corkboard") renderCorkboard();
      if (activeTab === "outliner") renderOutliner();
      const msg = `Split into ${res.part1?.path} + ${res.part2?.path} (↶ Undo)`;
      setStatus(msg);
      sdk.ui.emitLocal("toast", { message: msg });
      return res;
    } catch (err) {
      const errMsg = err.status === 409 ? `409 Split Conflict: ${err.message}` : `Split error: ${err.message}`;
      setStatus(errMsg);
      return { ok: false, error: err.message };
    }
  }

  container.querySelector("#scriv-btn-split")?.addEventListener("click", () => {
    splitCurrentScene();
  });

  container.querySelector("#scriv-btn-excise")?.addEventListener("click", async () => {
    if (!currentScene) return;
    const s = textarea.selectionStart;
    const e = textarea.selectionEnd;
    if (e <= s) {
      setStatus("Select a passage in the prose editor first to excise from GPU KV.");
      return;
    }
    const brick = findBrickForPath(sdk.getState(), currentScene.path);
    if (!brick) {
      setStatus("Mount scene to KV first before excising a passage.");
      return;
    }
    try {
      const res = await sdk.kv.exciseMarked(currentScene.path, textarea);
      await sdk.refreshState();
      setStatus(`Excised ${res.removed_chars} chars from GPU KV. ${res.notice}`);
    } catch (err) {
      setStatus(`Excise error: ${err.message}`);
    }
  });

  container.querySelector("#scriv-btn-mount-lore")?.addEventListener("click", async () => {
    if (!currentScene) return;
    const { meta } = parseFrontmatter(textarea.value || "");
    const linked = findMatchingLoreDocsForScene(currentScene.path, meta, sdk.getState());
    if (!linked.length) {
      setStatus("No linked lore files or graph neighbors found for this scene yet.");
      return;
    }
    let mountedCount = 0;
    for (const item of linked) {
      try {
        if (item.path) await sdk.kv.mountFile(item.path, "T1");
        else if (item.entityId) await sdk.kv.mountEntity(item.entityId, "T1");
        mountedCount += 1;
      } catch {
        // Respect guardrails silently if any linked item is spoiler-locked
      }
    }
    await sdk.refreshState();
    setStatus(`Mounted ${mountedCount} linked lore card(s) as T1`);
  });

  container.querySelector("#scriv-btn-apply-fm")?.addEventListener("click", () => {
    if (!currentScene) return;
    const rawChars = (container.querySelector("#scriv-fm-characters")?.value || "")
      .split(",")
      .map((x) => x.trim())
      .filter(Boolean);
    const rawDeps = (container.querySelector("#scriv-fm-depends-on")?.value || "")
      .split(",")
      .map((x) => x.trim())
      .filter(Boolean);
    const spoilerVal = container.querySelector("#scriv-fm-spoiler")?.value === "true";
    const rankRaw = (container.querySelector("#scriv-fm-order-rank")?.value || "").trim();
    const patch = {
      chapter: (container.querySelector("#scriv-fm-chapter")?.value || "").trim(),
      order_rank: rankRaw !== "" && !Number.isNaN(Number(rankRaw)) ? String(Math.floor(Number(rankRaw))) : "",
      story_time: (container.querySelector("#scriv-fm-story-time")?.value || "").trim(),
      pov: (container.querySelector("#scriv-fm-pov")?.value || "").trim(),
      status: (container.querySelector("#scriv-fm-status")?.value || "").trim(),
      location: (container.querySelector("#scriv-fm-location")?.value || "").trim(),
      characters: rawChars,
      depends_on: rawDeps,
      synopsis: (container.querySelector("#scriv-fm-synopsis")?.value || "").trim(),
      spoiler_locked: spoilerVal ? true : null,
    };
    textarea.value = applyFrontmatterPatch(textarea.value || "", patch);
    saveConflict.note(currentScene, textarea.value);
    undoHere.note();
    updateHeader(sdk.getState());
    updateProseStats();
    if (proseMode === "typeset") renderTypesetPreview();
    setStatus("Frontmatter updated in editor (press Ctrl+S to save)");
  });

  // Look at it again: a second version of the scene beside the first, and the person chooses
  let looking = null; // {stop} while the model reads
  async function lookAtScene() {
    const scene = currentScene;
    const host = container.querySelector("#scriv-look");
    if (!scene || looking || !host.hidden) return;
    const text = textarea.value;
    const { body } = parseFrontmatter(text);
    const at = text.lastIndexOf(body);
    if (!body.trim() || at < 0) return setStatus("There is no text to look at yet");
    const { lookAgain, bothHtml } = await import("/v2/modules/look_again.js");
    const ctl = new AbortController();
    let name = "";
    const close = () => {
      host.hidden = true;
      host.replaceChildren();
    };
    looking = { stop: () => (name ? sdk.chat.stop(name).catch(() => ctl.abort()) : ctl.abort()) };
    const line = document.createElement("span");
    const stop = document.createElement("button");
    stop.className = "btn btn-xs";
    stop.textContent = "Stop";
    stop.addEventListener("click", () => looking?.stop());
    line.textContent = "The model reads it again…";
    host.replaceChildren(line, stop);
    host.hidden = false;
    let res;
    try {
      res = await lookAgain({ draft: body.trim() }, { who: "The model", progress: (t) => (line.textContent = t), signal: ctl.signal, onNamed: (id) => (name = id || ""), send: sdk.chat.look });
    } catch (err) {
      res = { error: ctl.signal.aborted ? "" : err.message };
    }
    looking = null;
    if (!res.look) {
      close();
      return setStatus(res.error || (res.nothing ? "The model found nothing to change" : "Stopped. Your text is as it was"));
    }
    const { texts, notes } = res.look;
    host.innerHTML = bothHtml({ texts, notes }, -1);
    host.querySelectorAll("[data-look]").forEach((btn) => btn.addEventListener("click", () => {
      close();
      if (btn.dataset.look === "0") return setStatus("Your text stays as it is");
      if (currentScene?.path !== scene.path || textarea.value !== text) return setStatus("Not taken over: the text in the editor is another one by now");
      const start = at + body.length - body.trimStart().length;
      textarea.value = text.slice(0, start) + texts[1] + text.slice(start + body.trim().length);
      textarea.dispatchEvent(new Event("input"));
      setStatus("The second version is in the editor, not saved yet. Undo brings yours back");
    }));
  }
  container.querySelector("#scriv-btn-look")?.addEventListener("click", lookAtScene);

  // Inline Add Margin Comment form
  const submitMarginComment = async () => {
    if (!currentScene) return;
    const inp = container.querySelector("#scriv-cmt-input");
    const catSel = container.querySelector("#scriv-cmt-category");
    const text = (inp?.value || "").trim();
    if (!text) return;
    const { startLine, endLine, quote } = getSelectionLineRange();
    try {
      await sdk.comments.add({
        path: currentScene.path,
        text,
        startLine,
        endLine,
        quote,
        category: catSel?.value || "author",
        author: "Author",
      });
      if (inp) inp.value = "";
      await refreshAllCommentCounts();
      await loadCommentsForCurrentScene();
      renderBinderList();
      if (activeTab === "outliner") renderOutliner();
      if (activeTab === "corkboard") renderCorkboard();
      setStatus(`Added margin note on ${currentScene.path}`);
    } catch (err) {
      setStatus(`Add comment error: ${err.message}`);
    }
  };

  container.querySelector("#scriv-cmt-add-btn")?.addEventListener("click", () => submitMarginComment());
  container.querySelector("#scriv-cmt-input")?.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      submitMarginComment();
    }
  });

  container.querySelector("#scriv-highlight-dismiss")?.addEventListener("click", () => {
    highlightInfo = null;
    renderHighlightBanner();
  });

  textarea.addEventListener("input", (ev) => {
    saveConflict.note(currentScene, textarea.value);
    undoHere.note(ev?.inputType);
    updateProseStats();
    updateHeader(sdk.getState());
  });
  textarea.addEventListener("select", () => updateCommentRangeIndicator());
  textarea.addEventListener("mouseup", () => updateCommentRangeIndicator());
  textarea.addEventListener("keyup", () => updateCommentRangeIndicator());

  textarea.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
      ev.preventDefault();
      saveCurrentScene();
    } else if ((ev.ctrlKey || ev.metaKey) && ev.altKey && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      splitCurrentScene();
    } else undoHere.key(ev);
  });

  // Cards (Corkboard) controls
  container.querySelector("#scriv-cork-group")?.addEventListener("change", (ev) => {
    corkboardGroup = ev.target.value;
    renderCorkboard();
  });
  container.querySelectorAll("[data-cork-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      corkboardMode = btn.dataset.corkMode || "grid";
      renderCorkboard();
    });
  });
  container.querySelectorAll("[data-cork-order]").forEach((btn) => {
    btn.addEventListener("click", () => {
      corkboardOrder = btn.dataset.corkOrder || "telling";
      renderCorkboard();
    });
  });
  container.querySelector("#scriv-cork-refresh")?.addEventListener("click", () => scanManuscriptWorkspace(true));

  // Outliner Table controls
  container.querySelector("#scriv-outliner-search")?.addEventListener("input", (ev) => {
    outlinerFilter = ev.target.value || "";
    renderOutliner();
  });
  container.querySelector("#scriv-outliner-sort")?.addEventListener("change", (ev) => {
    outlinerSortKey = ev.target.value || "order";
    renderOutliner();
  });
  container.querySelector("#scriv-outliner-dir")?.addEventListener("click", () => {
    outlinerSortDir = outlinerSortDir === "asc" ? "desc" : "asc";
    renderOutliner();
  });
  container.querySelector("#scriv-outliner-group-toggle")?.addEventListener("click", () => {
    outlinerGroupByFolder = !outlinerGroupByFolder;
    renderOutliner();
  });
  // The checks of `.kvstudio/class.json`. Without one there is no button.
  const checksBtn = container.querySelector("#scriv-checks-run");
  sdk.checks?.list?.()
    .then((r) => checksBtn?.classList.toggle("scriv-hidden", !r?.checks?.length && !r?.damage))
    .catch(() => {});
  async function runChecks() {
    const host = container.querySelector("#scriv-checks-host");
    try {
      const res = await sdk.checks.run();
      const rows = (res.findings || []).map((f) => `
        <tr>
          <td>${escHtml(f.check)}</td>
          <td><button class="btn btn-xs scriv-check-open" data-path="${escHtml(f.path)}">${escHtml(f.path)}</button></td>
          <td>${escHtml(f.text)}</td>
          <td>${[["real", "Real"], ["wanted", "On purpose"], ["false alarm", "False alarm"]].map(([a, label]) =>
            `<button class="btn btn-xs scriv-check-answer" data-mark="${escHtml(f.mark)}" data-answer="${a}">${label}</button>`).join(" ")}</td>
        </tr>`);
      host.innerHTML = `
        ${res.damage ? `<div class="scriv-pill scriv-pill-warn">${escHtml(res.damage)}</div>` : ""}
        ${rows.length ? `<div class="scriv-outliner-wrap"><table class="scriv-outliner-table"><thead><tr><th>Check</th><th>File</th><th>Found</th><th>Your answer</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`
          : `<div class="scriv-doc-path">The checks found nothing new.</div>`}`;
      host.querySelectorAll(".scriv-check-open").forEach((btn) => btn.addEventListener("click", () => {
        proseMode = "single";
        sdk.ui.openTab("binder");
        openScene(btn.dataset.path);
      }));
      host.querySelectorAll(".scriv-check-answer").forEach((btn) => btn.addEventListener("click", async () => {
        try {
          await sdk.checks.answer(btn.dataset.mark, btn.dataset.answer);
        } catch (err) {
          setStatus(`Not saved: ${err.message}`);
        }
        await runChecks();
      }));
    } catch (err) {
      setStatus(`The checks did not run: ${err.message}`);
    }
  }
  checksBtn?.addEventListener("click", runChecks);
  container.querySelector("#scriv-outliner-refresh")?.addEventListener("click", () => scanManuscriptWorkspace(true));

  // Inline Typeset Preview controls
  container.querySelector("#scriv-typeset-size")?.addEventListener("change", (ev) => {
    typesetFontSize = Number(ev.target.value) || 16.5;
    renderTypesetPreview();
  });
  container.querySelector("#scriv-typeset-dropcap")?.addEventListener("click", (ev) => {
    typesetDropCap = !typesetDropCap;
    ev.target.textContent = `Drop-Cap: ${typesetDropCap ? "On" : "Off"}`;
    ev.target.classList.toggle("btn-accent", typesetDropCap);
    renderTypesetPreview();
  });
  container.querySelector("#scriv-typeset-sync")?.addEventListener("click", () => renderTypesetPreview());

  // Lore controls
  container.querySelector("#scriv-lore-refresh")?.addEventListener("click", async () => {
    await scanManuscriptWorkspace(true);
    await renderLoreTab();
  });
  container.querySelectorAll(".scriv-lore-filter").forEach((btn) => {
    btn.addEventListener("click", () => {
      loreFilter = btn.dataset.loreFilter || "all";
      container.querySelectorAll(".scriv-lore-filter").forEach((b) => {
        b.classList.toggle("btn-accent", b.dataset.loreFilter === loreFilter);
      });
      renderLoreTab();
    });
  });

  // -------------------------------------------------------------------------
  // Register WebMCP Tools STRICTLY in `book.*` namespace
  // -------------------------------------------------------------------------

  sdk.webmcp.registerTool(
    {
      name: "book.open_scene",
      description: "Open a manuscript scene or Markdown chapter in the Chronicler editor and optionally mount it as Hot T2.",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string" },
          mount_hot: { type: "boolean" },
        },
        required: ["path"],
      },
      risk: "read_ui",
      async handler({ path, mount_hot }) {
        proseMode = "single";
        sdk.ui.openTab("binder");
        return openScene(String(path), { mountHot: Boolean(mount_hot) });
      },
    },
    "chronicler"
  );

  sdk.webmcp.registerTool(
    {
      name: "book.highlight_passage",
      description: "Open a scene (if given) and highlight a specific passage line range in the Chronicler editor.",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string" },
          start_line: { type: "integer" },
          end_line: { type: "integer" },
          label: { type: "string" },
        },
        required: ["start_line", "end_line"],
      },
      risk: "read_ui",
      async handler({ path, start_line, end_line, label }) {
        proseMode = "single";
        if (path && (!currentScene || currentScene.path !== path)) {
          const opened = await openScene(String(path));
          if (!opened.ok) return opened;
        } else showTyped();
        const sLine = Math.max(1, Number(start_line));
        const eLine = Math.max(sLine, Number(end_line));
        highlightInfo = {
          startLine: sLine,
          endLine: eLine,
          label: label || "Highlighted Passage",
        };
        sdk.ui.openTab("binder");
        updateProseStageVisibility();
        renderHighlightBanner();
        selectTextareaLines(sLine, eLine);
        setStatus(`Highlighted passage lines ${sLine}–${eLine}`);
        return { ok: true, path: currentScene?.path || path || null, start_line: sLine, end_line: eLine };
      },
    },
    "chronicler"
  );

  sdk.webmcp.registerTool(
    {
      name: "book.toggle_corkboard",
      description: "Switch the Chronicler workbench view between binder, corkboard, outliner, typeset, and lore.",
      inputSchema: {
        type: "object",
        properties: {
          view: { type: "string", enum: ["binder", "corkboard", "outliner", "typeset", "lore"] },
        },
        required: ["view"],
      },
      risk: "read_ui",
      async handler({ view }) {
        const target = String(view || "corkboard");
        if (!VALID_VIEWS.has(target)) {
          return { ok: false, error: `Invalid view '${target}' (expected binder|corkboard|outliner|typeset|lore)` };
        }
        sdk.ui.openTab(target === "typeset" ? "binder" : target);
        switchPanel(target);
        return { ok: true, view: target };
      },
    },
    "chronicler"
  );

  sdk.webmcp.registerTool(
    {
      name: "book.reorder_scenes",
      description: "Reorder scenes under a chapter or manuscript folder via persisted contains(order) edges (confirm-gated).",
      inputSchema: {
        type: "object",
        properties: {
          parent_id: { type: "string" },
          ordered_child_ids: { type: "array", items: { type: "string" } },
        },
        required: ["parent_id", "ordered_child_ids"],
      },
      risk: "write_ui",
      async handler({ parent_id, ordered_child_ids }) {
        const res = await sdk.graph.reorder(String(parent_id), Array.isArray(ordered_child_ids) ? ordered_child_ids : []);
        await sdk.refreshState();
        sdk.ui.openTab("corkboard");
        renderBinderList();
        renderCorkboard();
        if (activeTab === "outliner") renderOutliner();
        return { ok: true, parent_id: res.parent_id, ordered_child_ids: res.ordered_child_ids };
      },
    },
    "chronicler"
  );

  sdk.webmcp.registerTool(
    {
      name: "book.add_margin_comment",
      description: "Attach a sidecar margin comment to a manuscript scene without altering prose.",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string" },
          text: { type: "string" },
          start_line: { type: "integer" },
          end_line: { type: "integer" },
          quote: { type: "string" },
          category: { type: "string", enum: ["continuity", "voice", "pacing", "spoiler", "author"] },
          author: { type: "string" },
        },
        required: ["path", "text"],
      },
      risk: "write_ui",
      async handler({ path, text, start_line, end_line, quote, category, author }, by) { // `by`: the agent that calls it
        const targetPath = String(path || currentScene?.path || "").trim();
        if (!targetPath) return { ok: false, error: "path is required" };
        const res = await sdk.comments.add({
          path: targetPath,
          text: String(text || ""),
          startLine: start_line ?? null,
          endLine: end_line ?? null,
          quote: quote || "",
          category: category || "continuity",
          author: by || author || null,
        });
        await refreshAllCommentCounts();
        if (currentScene && currentScene.path === targetPath) {
          await loadCommentsForCurrentScene();
        }
        renderBinderList();
        if (activeTab === "outliner") renderOutliner();
        if (activeTab === "corkboard") renderCorkboard();
        setStatus(`Added margin comment on ${targetPath}`);
        return { ok: true, comment: res.comment || res };
      },
    },
    "chronicler"
  );

  // -------------------------------------------------------------------------
  // Subscriptions & Initial Hydrate
  // -------------------------------------------------------------------------

  const unsubTab = sdk.ui.onLocal("tab_changed", ({ tabId }) => switchPanel(tabId));
  const unsubTheme = sdk.ui.onLocal("theme_changed", () => {
    if (proseMode === "typeset") renderTypesetPreview();
  });
  const unsubOpen = sdk.ui.onLocal("open_file", ({ path }) => {
    if (path) {
      proseMode = "single";
      sdk.ui.openTab("binder");
      openScene(path);
    }
  });
  const unsubSseSync = sdk.onEvent("state_sync", (ev) => {
    if (String(ev?.reason).startsWith("undo") || ev?.reason === "file_split" || ev?.reason === "files_commit") {
      docMetaCache.clear();
      scanManuscriptWorkspace(true)
        .then(async () => {
          if (currentScene) {
            const stillExists = manuscriptDocs.some((d) => d.path === currentScene.path) || saveConflict.kept(currentScene.path);
            if (!stillExists) {
              currentScene = null;
              textarea.value = "";
              updateProseStageVisibility();
              updateHeader(sdk.getState());
            } else if (proseMode === "single") {
              await openScene(currentScene.path);
            }
          }
        })
        .catch(() => {});
      return;
    }
    if (ev?.reason === "comment_added" || ev?.reason === "comment_resolved") {
      refreshAllCommentCounts()
        .then(() => {
          renderBinderList();
          if (currentScene && (!ev.path || ev.path === currentScene.path)) {
            return loadCommentsForCurrentScene();
          }
          return null;
        })
        .then(() => {
          if (activeTab === "outliner") renderOutliner();
          if (activeTab === "corkboard") renderCorkboard();
        })
        .catch(() => {});
    }
  });
  const unsubState = sdk.subscribe((st) => {
    updateHeader(st);
    renderBinderList();
    if (activeTab === "corkboard") renderCorkboard();
    if (activeTab === "outliner") renderOutliner();
    if (activeTab === "lore") renderLoreTab();
  });

  updateProseStageVisibility();
  const initialPath = ctx?.activeFilePath;
  if (initialPath && MD_EXTS.has(`.${String(initialPath).split(".").pop().toLowerCase()}`)) {
    openScene(initialPath);
  }
  await scanManuscriptWorkspace(true);

  return {
    unmount() {
      unsubTab();
      unsubTheme();
      unsubOpen();
      unsubSseSync();
      unsubState();
    },
  };
}

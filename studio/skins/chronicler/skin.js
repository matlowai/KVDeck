/**
 * KVLink Studio Built-in Skin: `chronicler` (Chronicler Manuscript)
 *
 * Book, Novel & Worldbuilding workbench:
 *  - Tab 1 (`binder`): Split Manuscript Binder + Distraction-Free Prose Editor + YAML Frontmatter Inspector + Linked Lore Strip
 *  - Tab 2 (`corkboard`): Reorderable Index-Card Grid backed by `contains(order)` edges (`sdk.graph.reorder`)
 *  - Tab 3 (`typeset`): CSP-sandboxed Serif Book-Page Live Preview synced to all 4 Studio themes
 *  - Tab 4 (`lore`): Characters / Locations / Arcs directory with 1-hop mount links + Layer 1 Spoiler-Shield Guardrail panel
 *  - Registers WebMCP tools strictly in `book.*`:
 *      book.open_scene, book.highlight_passage, book.toggle_corkboard, book.reorder_scenes
 */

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
};

const MD_EXTS = new Set([".md", ".markdown", ".mdx", ".txt"]);
const VALID_VIEWS = new Set(["binder", "corkboard", "typeset", "lore"]);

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
    "act",
    "pov",
    "status",
    "location",
    "characters",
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

function extractExcerpt(body, maxLen = 170) {
  const lines = String(body || "").split("\n");
  const prose = [];
  for (const ln of lines) {
    const t = ln.trim();
    if (!t || t.startsWith("#") || t.startsWith("```") || /^[-*_]{3,}$/.test(t)) continue;
    prose.push(t.replace(/[*_`[\]]/g, ""));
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
 * Render active Markdown scene into crisp serif book typography inside CSP-sandboxed iframe.
 */
function renderTypesetHtml(rawMarkdown, filePath, { theme = getCurrentStudioTheme(), fontSize = 16.5, dropCap = true } = {}) {
  const pal = TYPESET_THEME_PALETTES[theme] || TYPESET_THEME_PALETTES["sage-light"];
  const { meta, body } = parseFrontmatter(rawMarkdown);
  const words = countWords(body);
  const pages = Math.max(1, Math.ceil(words / 275));
  const readMin = formatReadingTime(words);

  const inlineFmt = (txt) =>
    escHtml(txt)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>")
      .replace(/--/g, "—");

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
    padding: 24px 18px 40px;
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
    padding: 36px 48px 42px;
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
  let binderCollapsed = false;
  let inspectorCollapsed = false;
  let useSansFont = false;
  let typesetFontSize = 16.5;
  let typesetDropCap = true;
  let binderFilter = "";
  let corkboardGroup = "__all__";
  let loreFilter = "all"; // "all" | "character" | "location" | "scene"

  let currentScene = null; // { path, content, originalContent, revision, mode, brick_id, kv_tier }
  let highlightInfo = null; // { startLine, endLine, label }
  let manuscriptDocs = []; // Array of { path, name, folder, size_bytes, mode, entityId, title, meta, headings, wordCount, excerpt, spoilerLocked }
  let docMetaCache = new Map(); // path -> { size_bytes, parsed }
  let guardrailsData = null;
  let dragCardId = null;

  container.innerHTML = `
    <div class="scriv-root">
      <!-- Tab 1: Manuscript (Split Binder + Distraction-Free Prose + Frontmatter/Lore Strip) -->
      <div class="scriv-panel ${activeTab === "binder" ? "active" : ""}" data-scriv-panel="binder">
        <div class="scriv-toolbar">
          <div class="scriv-toolbar-left">
            <button id="scriv-btn-toggle-binder" class="btn btn-xs" title="Toggle Manuscript Binder">☰ Binder</button>
            <span id="scriv-doc-title" class="scriv-doc-title">Manuscript Workbench</span>
            <span id="scriv-doc-tier" class="scriv-tier-badge">unmounted</span>
            <span id="scriv-doc-spoiler" class="scriv-pill scriv-pill-spoiler scriv-hidden">🛡️ Spoiler-Shield</span>
          </div>
          <div class="scriv-toolbar-right">
            <button id="scriv-btn-book-lens" class="btn btn-xs" title="Create or activate spoiler-safe Book Manuscript lens">✨ Create Book Lens</button>
            <button id="scriv-btn-font" class="btn btn-xs" title="Toggle Serif / Sans prose font">Aa Serif</button>
            <button id="scriv-btn-mount-lore" class="btn btn-xs" title="Mount linked character & location lore as T1">🧭 Mount Linked Lore</button>
            <button id="scriv-btn-hot-t2" class="btn btn-xs btn-emerald" title="Promote active scene to Hot T2">🔥 Hot T2</button>
            <button id="scriv-btn-excise" class="btn btn-xs btn-danger" title="Excise selected text from GPU KV">✂ Excise Selection</button>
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

            <div id="scriv-empty-wrap" class="scriv-empty-wrap"></div>

            <div id="scriv-prose-stage" class="scriv-prose-stage scriv-hidden">
              <textarea id="scriv-prose-textarea" class="scriv-prose-textarea" spellcheck="true" placeholder="Write your scene in Markdown…"></textarea>
            </div>

            <div id="scriv-inspector-strip" class="scriv-inspector-strip scriv-hidden">
              <div class="scriv-inspector-hdr">
                <span>YAML Frontmatter &amp; Linked Lore Context</span>
                <div class="scriv-card-actions-group">
                  <button id="scriv-btn-apply-fm" class="btn btn-xs btn-accent" title="Update YAML frontmatter without altering body prose">Apply Frontmatter</button>
                  <button id="scriv-btn-toggle-inspector" class="btn btn-xs">▾</button>
                </div>
              </div>
              <div class="scriv-fm-grid">
                <div class="scriv-fm-field">
                  <label for="scriv-fm-chapter">Chapter / Act</label>
                  <input id="scriv-fm-chapter" class="scriv-fm-input" placeholder="e.g. 1" />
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
                  <label for="scriv-fm-spoiler">Spoiler Shield</label>
                  <select id="scriv-fm-spoiler" class="scriv-fm-input">
                    <option value="false">Visible to Agent</option>
                    <option value="true">🛡️ spoiler_locked</option>
                  </select>
                </div>
              </div>
              <div class="scriv-fm-synopsis-row">
                <input id="scriv-fm-synopsis" class="scriv-fm-input" style="flex:1;" placeholder="One-line scene synopsis for the Corkboard index card…" />
              </div>
              <div id="scriv-linked-lore-row" class="scriv-linked-lore-row"></div>
            </div>

            <div class="scriv-statusbar">
              <span id="scriv-status-left">Ready</span>
              <span id="scriv-status-right">0 words · 0 min read</span>
            </div>
          </section>
        </div>
      </div>

      <!-- Tab 2: Corkboard (Reorderable Index-Card Grid) -->
      <div class="scriv-panel ${activeTab === "corkboard" ? "active" : ""}" data-scriv-panel="corkboard">
        <div class="scriv-toolbar">
          <div class="scriv-toolbar-left">
            <span class="scriv-doc-title">🗂 Scene Corkboard</span>
            <select id="scriv-cork-group" class="select-compact"></select>
            <span id="scriv-cork-stats" class="scriv-pill">0 scenes</span>
          </div>
          <div class="scriv-toolbar-right">
            <span class="scriv-doc-path">Drag cards or use ← / → to reorder chapters &amp; scenes</span>
            <button id="scriv-cork-refresh" class="btn btn-xs">↻ Refresh</button>
          </div>
        </div>
        <div class="scriv-scroll-pane">
          <div id="scriv-corkboard-grid" class="scriv-corkboard-grid"></div>
        </div>
      </div>

      <!-- Tab 3: Typeset Preview (Theme-Matched Serif Book Page) -->
      <div class="scriv-panel ${activeTab === "typeset" ? "active" : ""}" data-scriv-panel="typeset">
        <div class="scriv-toolbar">
          <div class="scriv-toolbar-left">
            <span id="scriv-typeset-title" class="scriv-doc-title">✒ Typeset Book Preview</span>
            <span id="scriv-typeset-meta" class="scriv-pill">0 words</span>
            <span class="badge badge-emerald">CSP Sandboxed</span>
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
        <iframe id="scriv-typeset-frame" class="scriv-typeset-frame" sandbox="allow-scripts"></iframe>
      </div>

      <!-- Tab 4: Lore & Spoiler Shield -->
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

  function setStatus(msg) {
    if (statusLeft) statusLeft.textContent = msg;
  }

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
      const ca = Number(a.meta?.chapter);
      const cb = Number(b.meta?.chapter);
      if (!Number.isNaN(ca) && !Number.isNaN(cb) && ca !== cb) return ca - cb;
      return a.path.localeCompare(b.path);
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

  async function scanManuscriptWorkspace(force = false) {
    try {
      const listing = await sdk.files.list("");
      const allFiles = listing.files || [];
      const mdFiles = allFiles.filter((f) => MD_EXTS.has(String(f.ext || "").toLowerCase()));
      const st = sdk.getState();

      // Prioritize manuscript/lore/docs folders first, cap eager reads to 50 files
      const priorityScore = (p) => {
        const low = p.toLowerCase();
        if (/^(chapters|scenes|manuscript|book|drafts)\//.test(low)) return 0;
        if (/^(lore|characters|locations|world|notes)\//.test(low)) return 1;
        if (/^docs\//.test(low)) return 2;
        return 3;
      };
      mdFiles.sort((a, b) => priorityScore(a.path) - priorityScore(b.path) || a.path.localeCompare(b.path));

      const docs = [];
      const slice = mdFiles.slice(0, 50);
      for (const f of slice) {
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
              excerpt: meta.synopsis ? String(meta.synopsis) : extractExcerpt(body),
              title: (headings[0]?.text || f.name.replace(/\.[^.]+$/, "")),
              spoilerLocked: isSpoilerLockedMeta(meta),
            };
            docMetaCache.set(f.path, { size_bytes: f.size_bytes, parsed });
          } catch {
            parsed = {
              meta: {},
              headings: [],
              wordCount: 0,
              excerpt: "",
              title: f.name.replace(/\.[^.]+$/, ""),
              spoilerLocked: false,
            };
          }
        }
        const ent = findEntityForPath(st, f.path);
        const entityId = ent?.id || slugifyId("ent", f.path);
        const spoilerLocked =
          parsed.spoilerLocked ||
          (Array.isArray(ent?.tags) && ent.tags.includes("spoiler_locked"));
        docs.push({
          path: f.path,
          name: f.name,
          folder: folderOfPath(f.path),
          size_bytes: f.size_bytes,
          mode: f.mode,
          entityId,
          ...parsed,
          spoilerLocked,
        });
      }

      manuscriptDocs = docs;
      renderBinderList();
      if (!currentScene) renderEmptyState();
      if (activeTab === "corkboard") renderCorkboard();
      if (activeTab === "lore") renderLoreTab();
    } catch (err) {
      setStatus(`Workspace scan error: ${err.message}`);
    }
  }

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

  function syncFrontmatterInspectorFromText() {
    const { meta } = parseFrontmatter(textarea.value || "");
    const setVal = (sel, v) => {
      const el = container.querySelector(sel);
      if (el) el.value = v ?? "";
    };
    setVal("#scriv-fm-chapter", meta.chapter ?? "");
    setVal("#scriv-fm-pov", meta.pov ?? "");
    setVal("#scriv-fm-status", meta.status ?? "");
    setVal("#scriv-fm-location", meta.location ?? "");
    setVal(
      "#scriv-fm-characters",
      Array.isArray(meta.characters) ? meta.characters.join(", ") : (meta.characters ?? "")
    );
    setVal("#scriv-fm-synopsis", meta.synopsis ?? "");
    const spEl = container.querySelector("#scriv-fm-spoiler");
    if (spEl) spEl.value = isSpoilerLockedMeta(meta) ? "true" : "false";

    const spBadge = container.querySelector("#scriv-doc-spoiler");
    if (spBadge) spBadge.classList.toggle("scriv-hidden", !isSpoilerLockedMeta(meta));

    renderLinkedLoreStrip(meta);
  }

  function findMatchingLoreDocsForScene(scenePath, meta, st) {
    const matches = new Map(); // path -> { label, kind, path, entityId }
    const names = new Set();
    if (meta.pov) names.add(String(meta.pov).trim().toLowerCase());
    if (Array.isArray(meta.characters)) {
      for (const c of meta.characters) names.add(String(c).trim().toLowerCase());
    }
    if (meta.location) names.add(String(meta.location).trim().toLowerCase());

    // 1. Match lore/character/location markdown files by name/stem
    for (const d of manuscriptDocs) {
      if (d.path === scenePath) continue;
      const stem = d.name.replace(/\.[^.]+$/, "").toLowerCase();
      const titleLow = String(d.title || "").toLowerCase();
      for (const nm of names) {
        if (!nm) continue;
        const firstWord = nm.split(/\s+/)[0];
        if (stem === nm || stem === firstWord || titleLow.includes(nm)) {
          matches.set(d.path, {
            label: d.title || d.name,
            kind: d.folder.toLowerCase().includes("loc") ? "location" : "lore",
            path: d.path,
            entityId: d.entityId,
          });
        }
      }
    }

    // 2. Match 1-hop graph neighbors via appears_in / located_in / set_in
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
    const niceTitle = heads[0]?.text || currentScene.path;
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
    const proseStage = container.querySelector("#scriv-prose-stage");
    const inspector = container.querySelector("#scriv-inspector-strip");
    if (!emptyWrap) return;

    if (currentScene) {
      emptyWrap.classList.add("scriv-hidden");
      proseStage?.classList.remove("scriv-hidden");
      inspector?.classList.remove("scriv-hidden");
      return;
    }
    emptyWrap.classList.remove("scriv-hidden");
    proseStage?.classList.add("scriv-hidden");
    inspector?.classList.add("scriv-hidden");

    const sampleDocs = manuscriptDocs.slice(0, 8);
    const mdButtons = sampleDocs.length
      ? sampleDocs
          .map(
            (d) =>
              `<button class="btn btn-xs btn-accent scriv-empty-open" data-path="${escHtml(d.path)}">📄 ${escHtml(d.path)}</button>`
          )
          .join("")
      : `<span class="scriv-doc-path">No Markdown files found yet — select any file from the left Workspace rail.</span>`;

    emptyWrap.innerHTML = `
      <div class="scriv-empty-card">
        <h3>📖 Chronicler Manuscript Workbench</h3>
        <p>
          Designed for novels, books, design docs, and worldbuilding vaults. Chronicler indexes
          <code>.md</code> files using <strong>YAML frontmatter</strong> (<code>chapter</code>, <code>pov</code>,
          <code>characters</code>, <code>location</code>, <code>status</code>, <code>synopsis</code>) to power the
          <strong>Binder</strong>, <strong>Reorderable Corkboard</strong>, <strong>Typeset Preview</strong>, and
          <strong>Layer 1 Spoiler-Shield Guardrails</strong>.
        </p>
        <pre class="scriv-fm-sample">---
chapter: 1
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
          <button id="scriv-empty-corkboard" class="btn btn-xs">🗂 Open Corkboard</button>
          <button id="scriv-empty-lore" class="btn btn-xs">🧭 Inspect Spoiler Shield</button>
        </div>
      </div>
    `;

    emptyWrap.querySelectorAll(".scriv-empty-open").forEach((b) => {
      b.addEventListener("click", () => openScene(b.dataset.path));
    });
    emptyWrap.querySelector("#scriv-empty-book-lens")?.addEventListener("click", () => {
      ensureAndActivateBookLens().catch((err) => setStatus(err.message));
    });
    emptyWrap.querySelector("#scriv-empty-corkboard")?.addEventListener("click", () => {
      sdk.ui.openTab("corkboard");
    });
    emptyWrap.querySelector("#scriv-empty-lore")?.addEventListener("click", () => {
      sdk.ui.openTab("lore");
    });
  }

  function renderBinderList() {
    const host = container.querySelector("#scriv-binder-list");
    if (!host) return;
    const st = sdk.getState();
    const q = binderFilter.trim().toLowerCase();

    const filtered = manuscriptDocs.filter((d) => {
      if (!q) return true;
      return (
        d.path.toLowerCase().includes(q) ||
        String(d.title || "").toLowerCase().includes(q) ||
        String(d.meta?.pov || "").toLowerCase().includes(q) ||
        String(d.meta?.status || "").toLowerCase().includes(q)
      );
    });

    if (!filtered.length) {
      host.innerHTML = `<div class="scriv-doc-path" style="padding:10px;">No matching Markdown scenes.</div>`;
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
          return `
            <button class="scriv-binder-item ${isActive ? "active" : ""}" data-path="${escHtml(d.path)}">
              <div class="scriv-binder-item-row">
                <span class="scriv-binder-item-title">${d.spoilerLocked ? "🛡️ " : ""}${escHtml(d.title || d.name)}</span>
                ${tier ? `<span class="scriv-tier-badge ${escHtml(tier)}">${escHtml(tier)}</span>` : ""}
              </div>
              <div class="scriv-binder-item-meta">
                ${d.meta?.chapter ? `<span>Ch.${escHtml(d.meta.chapter)}</span>` : ""}
                ${d.meta?.pov ? `<span class="scriv-pill scriv-pill-pov">${escHtml(d.meta.pov)}</span>` : ""}
                ${status ? `<span class="scriv-pill ${statusCls}">${escHtml(status)}</span>` : ""}
                <span>${d.wordCount.toLocaleString()}w</span>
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
      btn.addEventListener("click", () => openScene(btn.dataset.path));
    });
  }

  async function openScene(relPath, { mountHot = false } = {}) {
    try {
      const data = await sdk.files.read(relPath);
      currentScene = {
        path: data.path,
        content: data.content,
        originalContent: data.content,
        revision: data.revision || 1,
        mode: data.mode,
        brick_id: data.brick_id,
        kv_tier: data.kv_tier,
      };
      highlightInfo = null;
      renderHighlightBanner();
      textarea.value = data.content || "";
      renderEmptyState();
      syncFrontmatterInspectorFromText();
      updateProseStats();
      setStatus(`Opened ${data.path}`);

      if (mountHot) {
        await sdk.kv.promoteHot(data.path, true);
        await sdk.refreshState();
      }
      updateHeader(sdk.getState());
      renderBinderList();
      if (activeTab === "typeset") renderTypesetPreview();
      return { ok: true, path: data.path, revision: currentScene.revision };
    } catch (err) {
      setStatus(`Open failed: ${err.message}`);
      return { ok: false, error: err.message };
    }
  }

  async function saveCurrentScene() {
    if (!currentScene) return { ok: false, error: "No scene open" };
    setStatus("Saving scene + patching Hot T2…");
    try {
      const content = textarea.value;
      const res = await sdk.files.write(currentScene.path, content, {
        autoMountHot: true,
        expectedRevision: currentScene.revision,
      });
      currentScene.originalContent = content;
      currentScene.revision = res.revision || currentScene.revision + 1;
      docMetaCache.delete(currentScene.path);
      await sdk.refreshState();
      await scanManuscriptWorkspace(false);
      updateHeader(sdk.getState());
      updateProseStats();
      if (activeTab === "typeset") renderTypesetPreview();
      setStatus(`Saved ${currentScene.path} (rev v${currentScene.revision}) → Hot T2`);
      return { ok: true, revision: currentScene.revision };
    } catch (err) {
      setStatus(err.status === 409 ? `409 Conflict: ${err.message}` : `Save error: ${err.message}`);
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
  // Tab 2: Corkboard (Reorderable Index-Card Grid via `contains(order)`)
  // -------------------------------------------------------------------------

  async function persistSceneReorder(parentId, orderedDocs) {
    const st = sdk.getState();
    const orderedIds = [];
    // Ensure parent & child entities exist in Layer 2 graph before reordering `contains(order)`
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
      let eid = findEntityForPath(st, d.path)?.id || d.entityId;
      if (!st?.entities?.[eid]) {
        const up = await sdk.graph.upsertEntity({
          id: eid,
          kind: "file",
          title: d.title || d.name,
          uri: `file://${d.path}`,
          tags: d.spoilerLocked ? ["spoiler_locked"] : [],
          meta: { path: d.path, ...(d.meta || {}), word_count: d.wordCount },
        });
        eid = up.entity?.id || eid;
      }
      d.entityId = eid;
      orderedIds.push(eid);
    }
    await sdk.graph.reorder(parentId, orderedIds);
    await sdk.refreshState();
    setStatus(`Reordered ${orderedIds.length} scenes under ${parentId} (undoable via ↶ Undo)`);
    renderBinderList();
    renderCorkboard();
  }

  function renderCorkboard() {
    const grid = container.querySelector("#scriv-corkboard-grid");
    const groupSel = container.querySelector("#scriv-cork-group");
    const statsEl = container.querySelector("#scriv-cork-stats");
    if (!grid || !groupSel) return;
    const st = sdk.getState();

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
    const ordered = sortDocsByContainsOrder(groupDocs, st, parentId);
    const totalWords = ordered.reduce((acc, d) => acc + (d.wordCount || 0), 0);
    if (statsEl) {
      statsEl.textContent = `${ordered.length} scenes · ${totalWords.toLocaleString()} words`;
    }

    if (!ordered.length) {
      grid.innerHTML = `
        <div class="scriv-empty-card" style="grid-column: 1 / -1;">
          <h3>🗂 Corkboard Ready</h3>
          <p>No Markdown scenes found in this group. Add <code>.md</code> scenes (optionally with YAML <code>synopsis</code>, <code>pov</code>, and <code>status</code>) to arrange them on the Corkboard.</p>
        </div>
      `;
      return;
    }

    grid.innerHTML = ordered
      .map((d, idx) => {
        const brick = findBrickForPath(st, d.path);
        const tier = brick ? brick.tier : "";
        const mounted = Boolean(brick && brick.tier !== "T4");
        const status = d.meta?.status ? String(d.meta.status).toLowerCase() : "";
        const statusCls = status === "final" ? "scriv-pill-final" : (status === "revised" ? "scriv-pill-revised" : "scriv-pill-draft");
        const chars = Array.isArray(d.meta?.characters) ? d.meta.characters.slice(0, 4) : [];
        const cardCls = [
          "scriv-index-card",
          tier ? `tier-${tier}` : "",
          d.spoilerLocked ? "spoiler-card" : "",
        ]
          .filter(Boolean)
          .join(" ");

        return `
          <div class="${cardCls}" draggable="true" data-card-idx="${idx}" data-card-id="${escHtml(d.entityId)}" data-card-path="${escHtml(d.path)}">
            <div class="scriv-card-top">
              <span class="scriv-card-order">#${idx + 1}</span>
              <span class="scriv-card-title">${escHtml(d.title || d.name)}</span>
              <span class="scriv-tier-badge ${escHtml(tier)}">${tier || "—"}</span>
            </div>
            <div class="scriv-card-badges">
              ${d.meta?.chapter ? `<span class="scriv-pill">Ch. ${escHtml(d.meta.chapter)}</span>` : ""}
              ${d.meta?.pov ? `<span class="scriv-pill scriv-pill-pov">POV: ${escHtml(d.meta.pov)}</span>` : ""}
              ${status ? `<span class="scriv-pill ${statusCls}">${escHtml(status)}</span>` : ""}
              ${d.spoilerLocked ? `<span class="scriv-pill scriv-pill-spoiler">🛡️ Spoiler</span>` : ""}
            </div>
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
                <button class="btn btn-xs scriv-card-left" data-idx="${idx}" ${idx === 0 ? "disabled" : ""} title="Move left">←</button>
                <button class="btn btn-xs scriv-card-right" data-idx="${idx}" ${idx === ordered.length - 1 ? "disabled" : ""} title="Move right">→</button>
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
      })
      .join("");

    // Reorder via ← / → buttons
    grid.querySelectorAll(".scriv-card-left").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const i = Number(btn.dataset.idx);
        if (i <= 0) return;
        const next = [...ordered];
        [next[i - 1], next[i]] = [next[i], next[i - 1]];
        await persistSceneReorder(parentId, next);
      });
    });
    grid.querySelectorAll(".scriv-card-right").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const i = Number(btn.dataset.idx);
        if (i >= ordered.length - 1) return;
        const next = [...ordered];
        [next[i], next[i + 1]] = [next[i + 1], next[i]];
        await persistSceneReorder(parentId, next);
      });
    });

    // HTML5 drag-and-drop reordering
    grid.querySelectorAll(".scriv-index-card").forEach((card) => {
      card.addEventListener("dragstart", (ev) => {
        dragCardId = card.dataset.cardId;
        card.classList.add("dragging");
        ev.dataTransfer?.setData("text/plain", dragCardId);
      });
      card.addEventListener("dragend", () => {
        dragCardId = null;
        grid.querySelectorAll(".scriv-index-card").forEach((c) => c.classList.remove("dragging", "drag-over"));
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

    grid.querySelectorAll(".scriv-card-open").forEach((btn) => {
      btn.addEventListener("click", () => {
        sdk.ui.openTab("binder");
        openScene(btn.dataset.path);
      });
    });
    grid.querySelectorAll(".scriv-card-mount").forEach((btn) => {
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
    grid.querySelectorAll(".scriv-card-evict").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.evict(btn.dataset.bid);
        await sdk.refreshState();
        renderCorkboard();
      });
    });
  }

  // -------------------------------------------------------------------------
  // Tab 3: Typeset Preview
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
  // Tab 4: Lore & Spoiler Shield
  // -------------------------------------------------------------------------

  async function loadGuardrails() {
    try {
      guardrailsData = await sdk.guardrails.get();
    } catch {
      guardrailsData = null;
    }
  }

  function buildLoreDirectory(st) {
    const entries = new Map(); // key -> { id, name, kind, summary, path, entityId, linkedScenes: Set, headings: [] }

    const ensure = (key, init) => {
      if (!entries.has(key)) {
        entries.set(key, { ...init, linkedScenes: new Set(init.linkedScenes || []), headings: [...(init.headings || [])] });
      }
      return entries.get(key);
    };

    // 1. Scan workspace Markdown frontmatter & lore files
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
        // Track scenes & arcs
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

      // Extract characters & POV from frontmatter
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

    // 2. Merge explicit graph entities (`character`, `location`, `arc`, `chapter`) and `appears_in` / `located_in` edges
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

  async function renderLoreTab() {
    const shieldHost = container.querySelector("#scriv-shield-host");
    const grid = container.querySelector("#scriv-lore-grid");
    const countEl = container.querySelector("#scriv-lore-count");
    if (!shieldHost || !grid) return;

    await loadGuardrails();
    const st = sdk.getState();
    const summary = guardrailsData?.summary || st?.guardrailsSummary || {};
    const denyPatterns = summary.deny_patterns || ["notes/ending_spoilers/**"];
    const denyTags = summary.deny_tags || ["secret", "private", "spoiler_locked"];
    const lockedLenses = summary.lens_policy?.locked_lenses || [];

    shieldHost.innerHTML = `
      <div class="scriv-shield-card">
        <div class="scriv-shield-hdr">
          <span class="scriv-shield-title">🛡️ Layer 1 Spoiler-Shield Guardrails (Kernel-Enforced)</span>
          <span class="scriv-pill scriv-pill-spoiler">Zero Existence Oracle · Invisible to Agent</span>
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
    activeTab = tabId;
    container.querySelectorAll(".scriv-panel").forEach((p) => {
      p.classList.toggle("active", p.dataset.scrivPanel === tabId);
    });
    if (tabId === "corkboard") renderCorkboard();
    if (tabId === "typeset") renderTypesetPreview();
    if (tabId === "lore") renderLoreTab();
  }

  // -------------------------------------------------------------------------
  // Event Listeners
  // -------------------------------------------------------------------------

  container.querySelector("#scriv-btn-toggle-binder")?.addEventListener("click", () => {
    binderCollapsed = !binderCollapsed;
    container.querySelector("#scriv-manuscript-grid")?.classList.toggle("binder-collapsed", binderCollapsed);
  });

  container.querySelector("#scriv-btn-toggle-inspector")?.addEventListener("click", (ev) => {
    inspectorCollapsed = !inspectorCollapsed;
    container.querySelector("#scriv-inspector-strip")?.classList.toggle("collapsed", inspectorCollapsed);
    ev.target.textContent = inspectorCollapsed ? "▸" : "▾";
  });

  container.querySelector("#scriv-btn-font")?.addEventListener("click", (ev) => {
    useSansFont = !useSansFont;
    textarea.classList.toggle("font-sans", useSansFont);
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
      await sdk.kv.exciseRange(brick.id, s, e, currentScene.revision);
      await sdk.refreshState();
      setStatus(`Excised chars [${s}, ${e}] from GPU KV brick ${brick.id}`);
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
    const spoilerVal = container.querySelector("#scriv-fm-spoiler")?.value === "true";
    const patch = {
      chapter: (container.querySelector("#scriv-fm-chapter")?.value || "").trim(),
      pov: (container.querySelector("#scriv-fm-pov")?.value || "").trim(),
      status: (container.querySelector("#scriv-fm-status")?.value || "").trim(),
      location: (container.querySelector("#scriv-fm-location")?.value || "").trim(),
      characters: rawChars,
      synopsis: (container.querySelector("#scriv-fm-synopsis")?.value || "").trim(),
      spoiler_locked: spoilerVal ? true : null,
    };
    textarea.value = applyFrontmatterPatch(textarea.value || "", patch);
    updateHeader(sdk.getState());
    updateProseStats();
    if (activeTab === "typeset") renderTypesetPreview();
    setStatus("Frontmatter updated in editor (press Ctrl+S to save)");
  });

  container.querySelector("#scriv-highlight-dismiss")?.addEventListener("click", () => {
    highlightInfo = null;
    renderHighlightBanner();
  });

  textarea.addEventListener("input", () => {
    updateProseStats();
    updateHeader(sdk.getState());
  });

  textarea.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
      ev.preventDefault();
      saveCurrentScene();
    }
  });

  container.querySelector("#scriv-cork-group")?.addEventListener("change", (ev) => {
    corkboardGroup = ev.target.value;
    renderCorkboard();
  });
  container.querySelector("#scriv-cork-refresh")?.addEventListener("click", () => scanManuscriptWorkspace(true));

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
        if (path && (!currentScene || currentScene.path !== path)) {
          const opened = await openScene(String(path));
          if (!opened.ok) return opened;
        }
        const sLine = Math.max(1, Number(start_line));
        const eLine = Math.max(sLine, Number(end_line));
        highlightInfo = {
          startLine: sLine,
          endLine: eLine,
          label: label || "Highlighted Passage",
        };
        sdk.ui.openTab("binder");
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
      description: "Switch the Chronicler workbench view between binder, corkboard, typeset, and lore.",
      inputSchema: {
        type: "object",
        properties: {
          view: { type: "string", enum: ["binder", "corkboard", "typeset", "lore"] },
        },
        required: ["view"],
      },
      risk: "read_ui",
      async handler({ view }) {
        const target = String(view || "corkboard");
        if (!VALID_VIEWS.has(target)) {
          return { ok: false, error: `Invalid view '${target}' (expected binder|corkboard|typeset|lore)` };
        }
        sdk.ui.openTab(target);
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
        return { ok: true, parent_id: res.parent_id, ordered_child_ids: res.ordered_child_ids };
      },
    },
    "chronicler"
  );

  // -------------------------------------------------------------------------
  // Subscriptions & Initial Hydrate
  // -------------------------------------------------------------------------

  const unsubTab = sdk.ui.onLocal("tab_changed", ({ tabId }) => switchPanel(tabId));
  const unsubTheme = sdk.ui.onLocal("theme_changed", () => {
    if (activeTab === "typeset") renderTypesetPreview();
  });
  const unsubOpen = sdk.ui.onLocal("open_file", ({ path }) => {
    if (path) {
      sdk.ui.openTab("binder");
      openScene(path);
    }
  });
  const unsubState = sdk.subscribe((st) => {
    updateHeader(st);
    renderBinderList();
    if (activeTab === "corkboard") renderCorkboard();
    if (activeTab === "lore") renderLoreTab();
  });

  renderEmptyState();
  await scanManuscriptWorkspace(true);

  return {
    unmount() {
      unsubTab();
      unsubTheme();
      unsubOpen();
      unsubState();
    },
  };
}

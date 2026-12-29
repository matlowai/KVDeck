/**
 * KVDeck Studio Default Skin: `code_ide`
 *
 * Features:
 *  - Code / Markdown Editor with line numbers, live KV sync gutter (T2 emerald / T1 sky / T0 purple / T4 violet)
 *  - Ctrl+S real save + instant Hot T2 GPU patch + a check that nobody else changed the file
 *  - Right-click or toolbar selection -> Excise from KV / Mount as Hot T2
 *  - Sandboxed Live HTML / Markdown Preview pane (CSP blocks remote beacons)
 *  - Diff & Ephemeral T3 Tool Output tab with TTL countdown + Pin button
 *  - Docked KV Inspector (64-tok GPU Page Explorer w/ text->page highlighting + 96 GiB VRAM Block Graph)
 *  - Registers WebMCP tools: ui.open_file, ui.highlight_lines, ui.set_preview, kv.highlight_pages
 */

import { mountArenaPanel } from "./arena_panel.js";
import { mountCodingABPanel } from "./coding_ab_panel.js";
import { renderSharedVramChipsHtml } from "/viz_slot_ribbon.js";
import { mountSigkvConsole } from "/viz_sigkv_console.js";
import { mountTimelineDawPanel } from "/viz_timeline_daw.js";
import { renderVirtualAddressRuler, renderConservationSparkline } from "/viz_addr_ruler.js";
import { createSwarmGanttController } from "/viz_swarm_gantt.js";
import { mountSaveConflict } from "/save_conflict.js";
import { mountUndo } from "/undo_here.js";

const PREVIEW_CSP_META =
  `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:;">`;

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const PREVIEW_THEME_PALETTES = {
  "sage-light": {
    bg: "#eef5f0",
    surface: "#ffffff",
    codeBg: "#e4efe8",
    inlineCodeBg: "rgba(15, 35, 28, 0.08)",
    border: "#cfe0d6",
    text: "#0f231c",
    heading: "#0f231c",
    dim: "#264037",
    muted: "#4b685e",
    accent: "#1d7a5c",
    quoteBg: "rgba(29, 122, 92, 0.09)",
    rowStripe: "rgba(15, 35, 28, 0.03)",
  },
  manila: {
    bg: "#f5efe4",
    surface: "#fffdf7",
    codeBg: "#ede4d3",
    inlineCodeBg: "rgba(28, 23, 18, 0.08)",
    border: "#dfd2bc",
    text: "#1c1712",
    heading: "#1c1712",
    dim: "#3d3328",
    muted: "#6e6153",
    accent: "#b45309",
    quoteBg: "rgba(180, 83, 9, 0.09)",
    rowStripe: "rgba(28, 23, 18, 0.03)",
  },
  "evergreen-dark": {
    bg: "#0b1411",
    surface: "#111e19",
    codeBg: "#172822",
    inlineCodeBg: "rgba(110, 224, 180, 0.14)",
    border: "#233a32",
    text: "#ebf5f0",
    heading: "#ebf5f0",
    dim: "#c5dad1",
    muted: "#8aa89c",
    accent: "#6ee0b4",
    quoteBg: "rgba(110, 224, 180, 0.1)",
    rowStripe: "rgba(255, 255, 255, 0.025)",
  },
  midnight: {
    bg: "#0d1117",
    surface: "#161b22",
    codeBg: "#161b22",
    inlineCodeBg: "rgba(110, 118, 129, 0.28)",
    border: "#30363d",
    text: "#e6edf3",
    heading: "#f0f6fc",
    dim: "#c9d1d9",
    muted: "#8b949e",
    accent: "#58a6ff",
    quoteBg: "rgba(56, 189, 248, 0.08)",
    rowStripe: "rgba(255, 255, 255, 0.02)",
  },
  "archmage-dark": {
    bg: "#070b18",
    surface: "#0e162b",
    codeBg: "#15213d",
    inlineCodeBg: "rgba(167, 242, 235, 0.12)",
    border: "#2a4576",
    text: "#e6f0fa",
    heading: "#f2f8ff",
    dim: "#b8c7e0",
    muted: "#8ea6cc",
    accent: "#50a7f2",
    quoteBg: "rgba(80, 167, 242, 0.12)",
    rowStripe: "rgba(80, 167, 242, 0.05)",
  },
  "hc-dark": {
    bg: "#000000",
    surface: "#0b0f17",
    codeBg: "#141b26",
    inlineCodeBg: "rgba(255, 255, 255, 0.18)",
    border: "#94a3b8",
    text: "#ffffff",
    heading: "#ffffff",
    dim: "#f1f5f9",
    muted: "#dbe5f1",
    accent: "#7dd3fc",
    quoteBg: "rgba(125, 211, 252, 0.16)",
    rowStripe: "rgba(255, 255, 255, 0.07)",
  },
  "hc-light": {
    bg: "#ffffff",
    surface: "#ffffff",
    codeBg: "#f1f5f9",
    inlineCodeBg: "rgba(0, 0, 0, 0.10)",
    border: "#1e293b",
    text: "#000000",
    heading: "#000000",
    dim: "#0f172a",
    muted: "#1e293b",
    accent: "#00449e",
    quoteBg: "rgba(0, 68, 158, 0.10)",
    rowStripe: "rgba(0, 0, 0, 0.04)",
  },
};

/** A theme that has no colours of its own here takes those of the page. */
function paletteOfPage() {
  const css = getComputedStyle(document.documentElement);
  const v = (name, or) => css.getPropertyValue(name).trim() || or;
  const [bg, surface, border, text, muted, accent] = [v("--canvas", "#fff"), v("--surface", "#fff"), v("--border", "#ccc"), v("--text-1", "#111"), v("--text-2", "#555"), v("--emerald-hi", "#0a7")];
  const stripe = "color-mix(in srgb, currentColor 5%, transparent)";
  return { bg, surface, codeBg: surface, inlineCodeBg: "color-mix(in srgb, currentColor 12%, transparent)", border, text, heading: text, dim: text, muted, accent, quoteBg: stripe, rowStripe: stripe };
}

function getCurrentStudioTheme() {
  if (typeof document === "undefined") return "sage-light";
  return document.documentElement?.dataset?.theme || "sage-light";
}

function renderMarkdownToHtml(md, theme = getCurrentStudioTheme()) {
  const pal = PREVIEW_THEME_PALETTES[theme] || paletteOfPage();
  const lines = String(md || "").split("\n");
  const out = [];
  let inCode = false;
  let inList = false;
  let textAt = -2; // the last line of plain text: the next one belongs to the same paragraph

  const safeHref = (url) => {
    const u = String(url || "").trim();
    if (/^(https?:\/\/|#|\/|\.)/i.test(u)) return escHtml(u);
    return "#";
  };

  const inlineFmt = (txt) =>
    escHtml(txt)
      .replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt, src) => `<span class="md-img-pill" title="${escHtml(src)}">🖼 ${alt || src}</span>`)
      .replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, href) => `<a href="${safeHref(href)}" target="_blank" rel="noopener noreferrer">${label}</a>`)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  const splitRow = (line) =>
    line
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((c) => c.trim());

  const isTableSep = (line) => /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line);

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    if (raw.trim().startsWith("```")) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(inCode ? "</code></pre>" : "<pre><code>");
      inCode = !inCode;
      continue;
    }
    if (inCode) {
      out.push(escHtml(raw) + "\n");
      continue;
    }
    // Pipe tables
    if (raw.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      const headers = splitRow(raw);
      out.push("<table><thead><tr>" + headers.map((h) => `<th>${inlineFmt(h)}</th>`).join("") + "</tr></thead><tbody>");
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const cols = splitRow(lines[i]);
        out.push("<tr>" + cols.map((c) => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>");
        i += 1;
      }
      i -= 1;
      out.push("</tbody></table>");
      continue;
    }
    if (/^\s*([-*_])\1{2,}\s*$/.test(raw)) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push("<hr />");
      continue;
    }
    const h = raw.match(/^(#{1,6})\s+(.*)$/);
    if (h) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      const lvl = h[1].length;
      out.push(`<h${lvl}>${inlineFmt(h[2])}</h${lvl}>`);
      continue;
    }
    const bq = raw.match(/^\s*>\s?(.*)$/);
    if (bq) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(`<blockquote>${inlineFmt(bq[1])}</blockquote>`);
      continue;
    }
    const li = raw.match(/^\s*[-*]\s+(.*)$/);
    if (li) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${inlineFmt(li[1])}</li>`);
      continue;
    }
    if (inList && !raw.trim()) {
      out.push("</ul>");
      inList = false;
    }
    if (raw.trim()) {
      if (textAt === i - 1 && !/^\s*\d+[.)]\s/.test(raw)) out.push(out.pop().replace(/<\/p>$/, ` ${inlineFmt(raw)}</p>`));
      else out.push(`<p>${inlineFmt(raw)}</p>`);
      textAt = i;
    }
  }
  if (inList) out.push("</ul>");
  if (inCode) out.push("</code></pre>");

  return `<!DOCTYPE html><html><head><meta charset="utf-8">${PREVIEW_CSP_META}<style>
    body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:18px 24px;background:${pal.bg};color:${pal.text};line-height:1.62;max-width:900px;margin:0 auto;}
    a{color:${pal.accent};text-decoration:none;} a:hover{text-decoration:underline;}
    pre{background:${pal.codeBg};color:${pal.text};padding:12px 14px;border-radius:8px;border:1px solid ${pal.border};overflow:auto;}
    code{font-family:ui-monospace,Menlo,monospace;background:${pal.inlineCodeBg};color:${pal.heading};padding:1px 5px;border-radius:4px;font-size:0.88em;}
    pre code{background:transparent;padding:0;color:${pal.text};}
    h1,h2,h3{border-bottom:1px solid ${pal.border};padding-bottom:6px;color:${pal.heading};}
    hr{border:none;border-top:1px solid ${pal.border};margin:18px 0;}
    blockquote{margin:10px 0;padding:6px 14px;border-left:3px solid ${pal.accent};background:${pal.quoteBg};color:${pal.dim};border-radius:0 6px 6px 0;}
    table{width:100%;border-collapse:collapse;margin:14px 0;font-size:0.9em;background:${pal.surface};}
    th,td{border:1px solid ${pal.border};padding:6px 10px;text-align:left;color:${pal.text};}
    th{background:${pal.codeBg};color:${pal.heading};font-weight:600;}
    tr:nth-child(even) td{background:${pal.rowStripe};}
    .md-img-pill{display:inline-block;padding:2px 8px;border-radius:999px;background:${pal.surface};border:1px solid ${pal.border};color:${pal.muted};font-size:0.84em;}
  </style></head><body>${out.join("\n")}</body></html>`;
}

function wrapHtmlPreview(rawHtml) {
  const s = String(rawHtml || "");
  if (/<head[\s>]/i.test(s)) {
    return s.replace(/<head([^>]*)>/i, `<head$1>${PREVIEW_CSP_META}`);
  }
  return `<!DOCTYPE html><html><head><meta charset="utf-8">${PREVIEW_CSP_META}</head><body>${s}</body></html>`;
}

function computeSimpleDiff(oldText, newText) {
  const a = String(oldText || "").split("\n");
  const b = String(newText || "").split("\n");
  const maxLen = Math.max(a.length, b.length);
  const lines = [];
  for (let i = 0; i < maxLen; i++) {
    if (a[i] === b[i]) continue;
    if (a[i] !== undefined) lines.push({ kind: "del", text: `- L${i + 1}: ${a[i]}` });
    if (b[i] !== undefined) lines.push({ kind: "add", text: `+ L${i + 1}: ${b[i]}` });
  }
  return lines;
}

export async function mount(sdk, container, ctx) {
  let activeTab = ctx.activeTabId || "editor";
  let currentFile = null; // { path, content, originalContent, revision, mode, brick_id, kv_tier }
  let highlightRange = null; // { startLine, endLine, label }
  let customPreviewHtml = null;
  let highlightedPages = new Set();
  let selectedPageDetail = null;
  let ctxMenuEl = null;
  let lastKqlQuery = "from:benchmarks | where cutoffs == 0 | sort -pass_rate | top 15";
  let lastKqlResult = null;
  let lastCoverageReport = null;
  let kqlMode = "query"; // "query" | "coverage"
  let kvPerfSnap = null;
  let kvPerfLoading = false;
  let kvWaterfallBaselineId = null;
  let pinnedLibsState = null;
  let pinnedLibsLoading = false;
  let pinnedLibsError = null;
  let memSearchQuery = "";
  let memSearchScope = "all";
  let memSearchResult = null;
  let memSearchLoading = false;
  let memSearchError = null;
  let headroomState = null;
  let headroomError = null;
  let swarmPreset = "full_plus_trim";
  let swarmPlan = null;
  let swarmRun = null;
  let swarmRunning = false;
  let swarmError = null;
  let swarmLastPlanKey = "";

  container.innerHTML = `
    <div class="ide-root">
      <!-- Tab 1: Code / Markdown Editor -->
      <div class="ide-panel ${activeTab === "editor" ? "active" : ""}" data-ide-panel="editor">
        <div class="ide-toolbar" data-fold-bar="File tools">
          <div class="ide-toolbar-left">
            <span id="ide-filepath" class="ide-filepath">No file open — select one on the left</span>
            <span data-fold id="ide-tier-badge" class="badge">unmounted</span>
            <span data-fold id="ide-mode-badge" class="badge">ro</span>
          </div>
          <div class="ide-toolbar-right">
            <button data-fold id="ide-btn-mount-hot" class="btn btn-xs btn-emerald" title="Mount as Hot T2 on GPU" disabled>🔥 Hot T2</button>
            <button data-fold id="ide-btn-excise" class="btn btn-xs btn-danger" title="Excise selected text from GPU KV" disabled>✂ Excise Selection</button>
            <button data-fold id="ide-btn-wrap" class="btn btn-xs" title="Toggle line soft-wrap">↩ Wrap</button>
            <button id="ide-btn-undo" class="btn btn-xs" aria-label="Undo" disabled>↶<span class="ide-wide-only"> Undo</span></button>
            <button id="ide-btn-redo" class="btn btn-xs" title="Redo (Ctrl+Shift+Z)" aria-label="Redo" hidden>↷</button>
            <button id="ide-btn-save" class="btn btn-xs btn-accent" title="Save + Patch Hot T2 (Ctrl+S)" disabled><span>💾 Save<span class="ide-wide-only"> (Ctrl+S)</span></span></button>
          </div>
        </div>
        <div id="ide-save-conflict" class="ide-save-conflict" role="alert" hidden></div>
        <div class="ide-editor-wrap">
          <div id="ide-gutter" class="ide-gutter"></div>
          <textarea id="ide-textarea" class="ide-textarea" spellcheck="false" placeholder="Select a file from the left rail or ask the agent to open one via ui.open_file…"></textarea>
        </div>
        <div class="ide-statusbar">
          <span id="ide-status-branch" title="Git branch" hidden></span>
          <span id="ide-status-left">Ready</span>
          <span id="ide-status-memory" hidden></span>
          <span id="ide-status-right">0 lines · 0 chars</span>
        </div>
      </div>

      <!-- Tab 2: Live HTML / Markdown Preview -->
      <div class="ide-panel ${activeTab === "preview" ? "active" : ""}" data-ide-panel="preview">
        <div class="ide-toolbar">
          <div class="ide-toolbar-left">
            <span id="preview-title" class="ide-filepath">Sandboxed Live Preview</span>
            <span class="badge badge-emerald ide-wide-only">CSP Sandboxed</span>
          </div>
          <div class="ide-toolbar-right">
            <button id="preview-btn-file" class="btn btn-xs">Sync from Editor</button>
            <button id="preview-btn-demo" class="btn btn-xs btn-accent">HTML Demo</button>
          </div>
        </div>
        <iframe id="preview-iframe" class="preview-frame" title="Live sandboxed HTML and Markdown preview" sandbox="allow-scripts"></iframe>
      </div>

      <!-- Tab 3: Diff & Ephemeral T3 Tool Output -->
      <div class="ide-panel ${activeTab === "diff_tools" ? "active" : ""}" data-ide-panel="diff_tools">
        <div class="ide-scroll-pane">
          <div>
            <div class="section-hdr"><span>Unsaved Editor Diff</span></div>
            <div id="ide-diff-box" class="diff-box muted-label">No unsaved changes.</div>
          </div>
          <div>
            <div class="section-hdr"><span>Ephemeral T3 Tool Bricks (TTL Auto-Evict)</span></div>
            <div id="ide-t3-list" class="brick-list"></div>
          </div>
          <div>
            <div class="section-hdr"><span>Superseded T3 Tombstones</span></div>
            <div id="ide-tombstones" class="brick-list"></div>
          </div>
        </div>
      </div>

      <!-- Tab 4: Docked KV Inspector (SIGKV Console + 3-Bar Memory Hierarchy + Interactive KQL + 4-Zone Ruler + 64-tok Page Explorer) -->
      <div class="ide-panel ${activeTab === "kv_inspector" ? "active" : ""}" data-ide-panel="kv_inspector">
        <div class="ide-scroll-pane">
          <div id="kv-sigkv-console-host"></div>

          <div class="vram-card">
            <div class="section-hdr">
              <span>Memory Hierarchy Telemetry (3-Tier)</span>
              <button id="kv-btn-refresh-vram" class="btn btn-xs">↻ Refresh</button>
            </div>
            <div id="vram-hover-readout" class="hover-readout muted-label">Hover any memory bar segment for exact GiB, %, pages, tokens &amp; provenance.</div>
            <div id="vram-graph-body"></div>
          </div>

          <div class="vram-card" id="kv-waterfall-card">
            <div class="section-hdr">
              <span>Link Bandwidth Waterfall &amp; KVB3 Storage Contract</span>
              <span id="kv-waterfall-status-badge" class="badge">[measured / receipt]</span>
            </div>
            <div id="kv-waterfall-body">
              <div class="muted-label">Loading bandwidth waterfall &amp; KVB3 storage contract…</div>
            </div>
          </div>

          <div class="vram-card" id="kv-pinned-libs-card">
            <div class="section-hdr">
              <span>Pinned Read-Only KVB3 Libraries (Write-Once · 0 B/Read Wear)</span>
              <span id="kv-pinned-libs-badge" class="badge badge-emerald">Auto Spill OFF · Manual Ready</span>
            </div>
            <div class="muted-label" style="font-size:11px;margin-bottom:6px;">
              Automatic active KV spill to SSD stays <strong>OFF</strong> to protect endurance. Manually pin static libraries, reference docs, or world bibles here for write-once <code>.kvb3</code> indexing — unlimited reads at <code>15.8–22.75 GB/s</code> cost <strong>0 B</strong> of SSD write wear.
            </div>
            <div class="pinned-lib-form">
              <input id="pinned-lib-name" class="input-compact" placeholder="Pack name (e.g. KVDeck Core Docs)" />
              <input id="pinned-lib-paths" class="input-compact" placeholder="Static paths (comma-separated, e.g. docs/ARCHITECTURE.md, kvlink/kvb_format.py)" />
              <select id="pinned-lib-primer" class="select-compact" title="Canonical Domain Primer (v1.1 golden-hash locked, >=512t Law #1)">
                <option value="auto">Primer: Auto</option>
                <option value="canon:code_py:v1">canon:code_py:v1</option>
                <option value="canon:code_systems:v1">canon:code_systems:v1</option>
                <option value="canon:docs_md:v1">canon:docs_md:v1</option>
              </select>
              <input id="pinned-lib-kvb3-path" class="input-compact" placeholder="Optional .kvb3 artifact path (CRC32C verified on disk → Helios P0-3)" title="Optional precompiled .kvb3 file path for Helios P0-3 /v1/kv/register_kvb3 zero-re-prefill Stripped import" />
              <div class="pinned-lib-actions" style="grid-column: 1 / -1;">
                <button id="pinned-lib-fill-btn" class="btn btn-xs" title="Fill with currently open file or mounted T1 files">+ Fill Open/T1</button>
                <button id="pinned-lib-add-btn" class="btn btn-xs btn-accent" title="Explicit one-time write opt-in (human token gated)">📌 Pin Read-Only</button>
              </div>
            </div>
            <div id="kv-pinned-libs-body">
              <div class="muted-label">Loading pinned read-only libraries…</div>
            </div>
          </div>

          <div class="vram-card" id="kv-mem-search-card">
            <div class="section-hdr">
              <span>Hybrid GraphRAG Search (<code>mem.search</code> · Exact + 5-arg FTS5 + 1-hop PPR)</span>
              <span id="kv-mem-search-badge" class="badge badge-T1">Ready · Guardrailed</span>
            </div>
            <div class="mem-search-form">
              <select id="mem-search-scope" class="select-compact" title="Search scope">
                <option value="all">Scope: All</option>
                <option value="workspace">Scope: Workspace</option>
                <option value="libraries">Scope: Pinned RO Libs</option>
              </select>
              <input id="mem-search-input" class="input-compact" placeholder="Search symbols, paths, or 1-hop graph neighbors (e.g. read_kvb3, GuardrailsEngine)…" />
              <button id="mem-search-run-btn" class="btn btn-xs btn-accent">▶ Search</button>
            </div>
            <div id="kv-mem-search-body">
              <div class="muted-label" style="font-size:11px;">Run a query (or press <code>⌘K</code> → <code>mem:&lt;query&gt;</code>) to rank exact symbols, 5-arg FTS5 BM25 hits, and 1-hop graph bridge files. Stage candidates into RAM Headroom with <strong>0 active GPU attention tokens</strong>.</div>
            </div>
          </div>

          <div class="vram-card" id="kv-headroom-drawer">
            <div class="section-hdr">
              <span>Staged in RAM Headroom (0 Attention Cost)</span>
              <span id="kv-headroom-badge" class="badge badge-emerald">0 Active GPU Tokens · Does Not Distract &lt;think&gt;</span>
            </div>
            <div id="kv-headroom-body">
              <div class="muted-label" style="font-size:11px;">No candidates staged in RAM headroom yet.</div>
            </div>
          </div>

          <div class="vram-card">
            <div class="section-hdr">
              <span>Context Query Engine (KQL · Read-Only Catalog)</span>
              <span id="kql-status-badge" class="badge">SQLite Derived</span>
            </div>
            <div class="kql-presets">
              <button class="btn btn-xs kql-preset-btn" data-kql="from:benchmarks | where cutoffs == 0 | sort -pass_rate | top 15">Benchmarks (0 Cutoffs)</button>
              <button class="btn btn-xs kql-preset-btn" data-kql="from:benchmarks | where suite in (exp_f3_canon_primer, kvb3_io_bench, arch2_dense_transfer, shadow_curator_replay) | sort -pass_rate | top 20">Exp F3 / KVB3 / Arch #2</button>
              <button class="btn btn-xs kql-preset-btn" data-kql="from:benchmarks | where suite in (phaseA_factorial, featurebench, terminal_bench, swebench_ood28) | sort -pass_rate | top 20">Phase A / Swarms</button>
              <button class="btn btn-xs kql-preset-btn" data-kql="residency:vram_active,vram_warm,ram_warm,nvme_cold | sort -tokens">Active &amp; Warm KV</button>
              <button class="btn btn-xs kql-preset-btn" data-kql="from:benchmarks | stats avg(mean_gen), max(max_gen), count() by arm">Stats by Arm</button>
              <button class="btn btn-xs kql-preset-btn" data-kql="__coverage__">Unmapped Receipts</button>
            </div>
            <div class="kql-input-row">
              <input id="kql-input" class="input-compact kql-input" value="from:benchmarks | where cutoffs == 0 | sort -pass_rate | top 15" placeholder="from:benchmarks | where cutoffs == 0 | sort -pass_rate | top 10" />
              <button id="kql-run-btn" class="btn btn-xs btn-accent">▶ Run KQL</button>
            </div>
            <div id="kql-results-host" class="kql-results-host">
              <div class="muted-label">Click a preset chip or Run KQL to query benchmark receipts, bricks, residency &amp; graph hops.</div>
            </div>
          </div>

          <div id="kv-addr-ruler-host"></div>

          <div>
            <div class="section-hdr">
              <span>64-Token GPU Page Explorer (Click a Page to Inspect / Excise)</span>
            </div>
            <div id="kv-page-explorer" class="brick-list"></div>
          </div>
        </div>
      </div>

      <!-- Tab 5: Split Swarm Multi-View Compare Panel -->
      <div class="ide-panel ${activeTab === "swarm" ? "active" : ""}" data-ide-panel="swarm">
        <div class="swarm-control-strip">
          <div class="swarm-control-row">
            <label class="selector-group" title="Multi-View KV Swarm Preset">
              <span class="selector-label">Preset</span>
              <select id="swarm-preset-select" class="select-compact" aria-label="Multi-View KV Swarm Preset">
                <option value="full_plus_trim">Full + Trim (Phase A Winner)</option>
                <option value="order_permutations">4-Way Reorder</option>
                <option value="dpo_ab">DPO Scale A/B</option>
                <option value="editorial_critique">Editorial Critique (Story Time × POV × Blind Reader)</option>
              </select>
            </label>
            <button id="swarm-btn-refresh" class="btn btn-xs" title="Recompute multi-view KV lanes from mounted bricks">↻ Refresh Plan</button>
            <span id="swarm-status-badge" class="badge">Ready · 64k floor</span>
          </div>
          <div class="swarm-prompt-row">
            <textarea
              id="swarm-prompt-input"
              class="swarm-prompt-input"
              rows="2"
              placeholder="Enter prompt to fan out across parallel KV Views (0.5–1ms compose per lane, ≥64k thinking floor)…"
            ></textarea>
            <button id="swarm-btn-run" class="btn btn-accent swarm-run-btn" title="Run parallel multi-view swarm across planned KV lanes">⚡ Run Parallel Swarm</button>
          </div>
        </div>
        <div class="ide-scroll-pane swarm-body">
          <div id="swarm-gantt-strip" class="swarm-gantt-strip"></div>
          <div id="swarm-grid" class="swarm-grid"></div>
        </div>
      </div>

      <!-- Tab 6: Live KV-GraphRAG OS Split-Screen Arena & Flight Recorder (Wave U4) -->
      <div class="ide-panel ${activeTab === "arena" ? "active" : ""}" data-ide-panel="arena">
        <div id="ide-arena-host" class="arena-host"></div>
      </div>

      <!-- Tab 7: Side-by-Side Real Coding A/B Workbench (KVDeck-OS vs Pi / Classic KV Chain) -->
      <div class="ide-panel ${activeTab === "coding_ab" ? "active" : ""}" data-ide-panel="coding_ab">
        <div id="ide-coding-ab-host" class="arena-host"></div>
      </div>

      <!-- Tab 8: DAW / OTel Multi-Track Timeline, Time-Travel Inspector & Harness Replay Lab -->
      <div class="ide-panel ${activeTab === "timeline" ? "active" : ""}" data-ide-panel="timeline">
        <div id="ide-timeline-daw-host" class="arena-host"></div>
      </div>
    </div>
  `;

  const textarea = container.querySelector("#ide-textarea");
  const gutter = container.querySelector("#ide-gutter");
  const statusLeft = container.querySelector("#ide-status-left");
  const statusRight = container.querySelector("#ide-status-right");
  const previewFrame = container.querySelector("#preview-iframe");
  const wrapButton = container.querySelector("#ide-btn-wrap");
  // Version 2 puts an editor with colours in the place of the field. It answers for the field, so little below asks which of them it is.
  const box = await ctx?.codeBox?.(textarea, {
    place: ({ line, column, cursors, selected, language, indent }) => {
      if (!currentFile) return;
      const marked = cursors > 1 ? ` (${cursors} cursors)` : selected ? ` (${selected} marked)` : "";
      statusRight.textContent = `Ln ${line}, Col ${column}${marked} · ${indent === "\t" ? "Tabs" : `Spaces: ${indent.length}`} · ${language}`;
    },
    wrapping: (on) => wrapButton?.classList.toggle("btn-accent", on),
  });
  if (box) {
    gutter.hidden = true;
    container.querySelector(".ide-toolbar").addEventListener("mousedown", (ev) => ev.target.closest("button") && ev.preventDefault()); // the cursor stays in the text
    const name = (id, text, title) => Object.assign(container.querySelector(id), { textContent: text, title });
    name("#ide-btn-mount-hot", "Load into memory", "The model reads this file now and keeps it in its memory (Hot T2)");
    name("#ide-btn-excise", "Hide from the model", "The marked lines stay in the file, but no model gets them (Excise)");
    name("#ide-btn-wrap", "Wrap lines", "Break long lines at the edge (Alt+Z)");
    name("#ide-btn-save", "Save", "Save (Ctrl+S). If the model has the file in its memory, it gets the new text at once");
    name("#ide-filepath", "No file open", "");
    container.querySelector("#ide-tier-badge").hidden = container.querySelector("#ide-mode-badge").hidden = true;
    statusLeft.textContent = statusRight.textContent = "";
  }
  const AGENT_MAY = { ro: ["agent: read only", "A rule of yours: agents may read this file, not change it"], confirm_write: ["agent: asks first", "An agent has to ask before it changes this file"] };
  const saveConflict = mountSaveConflict({
    host: container.querySelector("#ide-save-conflict"), textarea, open: (path) => openFile(path, { fromDisk: true }), save: (how) => saveCurrentFile(how),
    file: () => currentFile, changed: (paths) => sdk.ui.emitLocal("unsaved_files", { paths }),
  });

  const undoHere = mountUndo({
    textarea, undoButton: container.querySelector("#ide-btn-undo"), redoButton: container.querySelector("#ide-btn-redo"),
    file: () => currentFile, settled: () => saving, lastStep: sdk.files.lastStep, takeBack: sdk.files.takeBack,
    open: openFile, say: (text) => (statusLeft.textContent = text), tell: (message) => sdk.ui.emitLocal("toast", { message }),
  });

  const arenaCtrl = mountArenaPanel(sdk, container.querySelector("#ide-arena-host"), {
    onActivateArenaTab: () => sdk.ui.openTab("arena"),
  });
  const codingAbCtrl = mountCodingABPanel(sdk, container.querySelector("#ide-coding-ab-host"), {
    onActivateTab: () => sdk.ui.openTab("coding_ab"),
  });
  const timelineDawCtrl = mountTimelineDawPanel(container.querySelector("#ide-timeline-daw-host"), sdk);
  const swarmGanttCtrl = createSwarmGanttController(container.querySelector("#swarm-gantt-strip"), {
    onOpenTimeline: () => sdk.ui.openTab("timeline"),
  });

  const sigkvCtrl = mountSigkvConsole(sdk, container.querySelector("#kv-sigkv-console-host"), {
    onAfterHotswap: async () => {
      await sdk.refreshState();
    },
  });

  function switchPanel(tabId) {
    activeTab = tabId;
    document.body.classList.toggle("arena-cinema-mode", tabId === "arena" || tabId === "coding_ab");
    if (tabId !== "arena" && tabId !== "coding_ab") {
      document.body.classList.remove("arena-fullscreen-mode");
    }
    container.querySelectorAll(".ide-panel").forEach((p) => {
      p.classList.toggle("active", p.dataset.idePanel === tabId);
    });
    if (tabId === "timeline") {
      timelineDawCtrl?.refresh();
    }
    if (tabId === "preview") refreshPreview();
    if (tabId === "diff_tools") renderDiffAndT3(sdk.getState());
    if (tabId === "kv_inspector") {
      renderKVInspector(sdk.getState());
      sigkvCtrl?.refresh();
    }
    if (tabId === "swarm") {
      renderSwarmPanel(sdk.getState());
      refreshSwarmPlan({ silent: true });
    }
    if (tabId === "arena") {
      arenaCtrl.refresh();
    }
    if (tabId === "coding_ab") {
      codingAbCtrl.refresh();
    }
  }

  function currentFileBrick(st) {
    if (!currentFile || !st) return null;
    return (st.activeBricks || []).find((b) => b.file === currentFile.path) || null;
  }

  /** Point at these lines and bring them into sight. */
  function showLines(range) {
    highlightRange = range;
    renderGutter();
    if (box) return box.show(range);
    textarea.scrollTop = Math.max(0, (range.startLine - 4) * 18.6);
    gutter.scrollTop = textarea.scrollTop;
  }

  function setWrap(on) {
    if (box) return box.setWrap(on);
    textarea.classList.toggle("soft-wrap", on);
    wrapButton?.classList.toggle("btn-accent", on);
  }

  function renderGutter() {
    if (box) return box.setTier(currentFileBrick(sdk.getState())?.tier);
    const text = textarea.value || "";
    const lineCount = Math.max(1, text.split("\n").length);
    const st = sdk.getState();
    const brick = currentFileBrick(st);
    const tier = brick ? brick.tier : currentFile?.kv_tier || "";

    const parts = [];
    for (let i = 1; i <= lineCount; i++) {
      const isHl = highlightRange && i >= highlightRange.startLine && i <= highlightRange.endLine;
      parts.push(`<div class="gutter-line ${isHl ? "hl" : ""}"><span>${i}</span><span class="gutter-kv-bar ${tier}"></span></div>`);
    }
    gutter.innerHTML = parts.join("");
    gutter.scrollTop = textarea.scrollTop;
    statusRight.textContent = `${lineCount} lines · ${text.length} chars${currentFile ? ` · rev v${currentFile.revision}` : ""}`;
  }

  function updateEditorHeader(st) {
    const fpEl = container.querySelector("#ide-filepath");
    const tierEl = container.querySelector(box ? "#ide-status-memory" : "#ide-tier-badge");
    const modeEl = container.querySelector("#ide-mode-badge");
    const hasFile = Boolean(currentFile);
    const btnSave = container.querySelector("#ide-btn-save");
    const btnHot = container.querySelector("#ide-btn-mount-hot");
    const btnExcise = container.querySelector("#ide-btn-excise");
    if (btnSave) btnSave.disabled = !hasFile;
    if (btnHot) btnHot.disabled = !hasFile;
    if (btnExcise) btnExcise.disabled = !hasFile;
    if (!currentFile) {
      if (box) {
        fpEl.textContent = "No file open";
        tierEl.hidden = modeEl.hidden = true;
        statusRight.textContent = "";
        return;
      }
      fpEl.textContent = "No file open — select one on the left";
      tierEl.className = "badge";
      tierEl.textContent = "unmounted";
      return;
    }
    const dirty = textarea.value !== currentFile.originalContent ? " •" : "";
    fpEl.textContent = `${currentFile.path}${dirty}`;
    const brick = currentFileBrick(st);
    const tier = brick ? brick.tier : "unmounted";
    tierEl.className = `badge ${brick ? `badge-${tier}` : ""}`;
    tierEl.textContent = brick ? `${tier} (${brick.tokens}t)` : "unmounted";
    if (box) {
      tierEl.hidden = false;
      tierEl.className = `ide-status-memory${brick ? " is-loaded" : ""}`;
      const asText = brick?.residency === "TEXT_ONLY"; // this server stores nothing
      tierEl.textContent = brick ? `${asText ? "Goes along with each question" : "In the model's memory"}: ${Number(brick.tokens).toLocaleString()} tokens` : currentFile.hidden ? "Hidden from models" : "Not loaded";
      tierEl.title = brick ? `Tier ${tier}` : currentFile.hidden || "The model can still find this file and read it when a question needs it";
      btnHot.textContent = brick ? "Take out of memory" : "Load into memory";
      btnHot.title = brick ? "The file stays on the disk. The model can read it again when it needs it (Evict)" : "The model reads this file now and keeps it in its memory (Hot T2)";
      const [text, title] = AGENT_MAY[currentFile.mode] || ["", ""];
      Object.assign(modeEl, { hidden: !text, textContent: text, title, className: "badge badge-warn" });
      return;
    }
    modeEl.textContent = currentFile.mode || "ro";
    modeEl.className = `badge ${currentFile.mode === "rw" ? "badge-emerald" : "badge-warn"}`;
  }

  async function openFile(relPath, { mountHot = false, fromDisk = false } = {}) {
    try {
      const data = await sdk.files.read(relPath).catch((err) => {
        if (fromDisk) throw err;
        return saveConflict.gone(err, relPath);
      });
      const left = fromDisk ? null : saveConflict.kept(data.path, data);
      const stays = Boolean(left) && left === currentFile;
      const same = currentFile?.path === data.path;
      currentFile = left || {
        path: data.path,
        content: data.content,
        originalContent: data.content,
        contentHash: data.content_hash || null,
        revision: data.revision || 1,
        mode: data.mode,
        brick_id: data.brick_id,
        kv_tier: data.kv_tier,
        hidden: data.hidden || "",
      };
      highlightRange = null;
      const text = left ? left.text : data.content;
      if (textarea.value !== text) {
        if (box && same) box.renewed(text);
        else textarea.value = text;
      }
      box?.opened(data.path);
      box?.setHidden(data.hidden_lines);
      if (!stays || data.gone || left.wasGone) { // the line about it says something else then
        left && (left.wasGone = Boolean(data.gone));
        saveConflict.close();
        saveConflict.showKept();
      }
      statusLeft.textContent = data.gone ? `${data.path} is not there any more` : `Opened ${data.path}${box ? "" : ` (${data.est_tokens}t)`}`;
      if (mountHot) {
        await sdk.kv.promoteHot(data.path, true);
        await sdk.refreshState();
      }
      const isProseFile = /\.(md|markdown|mdx|txt)$/i.test(data.path || "");
      setWrap(isProseFile);
      undoHere.opened();
      updateEditorHeader(sdk.getState());
      renderGutter();
      if (activeTab === "preview") refreshPreview();
      sdk.ui.emitLocal("file_shown", { path: data.path, again: fromDisk && same });
      return { ok: true, path: data.path, revision: currentFile.revision };
    } catch (err) {
      statusLeft.textContent = `Open failed: ${err.message}`;
      return { ok: false, error: err.message };
    }
  }

  // One save after the other: the next one has to know what the last one wrote.
  let saving = Promise.resolve();
  function saveCurrentFile(how) {
    const file = currentFile;
    const content = textarea.value;
    saveConflict.note(file, content);
    saving = saving.then(() => file && saveFile(file, content, how));
    return saving;
  }

  async function saveFile(file, content, { hash = file.contentHash, to = file.path } = {}) {
    statusLeft.textContent = box ? "Saving…" : "Saving + patching KV brick on GPU…";
    try {
      const res = await sdk.files.write(to, content, {
        autoMountHot: true,
        preserveSlot: true,
        expectedHash: hash,
        storeLater: Boolean(box), // the older page shows how the model server took it
      });
      const from = file.path;
      file.path = to;
      if (from !== to && file === currentFile) sdk.ui.emitLocal("file_shown", { path: to, was: from });
      file.originalContent = content;
      file.contentHash = res.content_hash;
      file.revision = res.revision || file.revision + 1;
      file.brick_id = res.brick?.id || file.brick_id;
      saveConflict.saved(file);
      undoHere.saved(file, from);
      const mbr = res.mid_bus_receipt;
      if (box) statusLeft.textContent = `Saved ${file.path}`;
      else if (mbr && mbr.back_count > 0) {
        statusLeft.textContent = `✓ MID-BUS PATCHED ${file.path} (slot #${mbr.slot_num}/${mbr.total_bricks} · ${mbr.patch_extract_ms}ms) · ${mbr.front_count} front + ${mbr.back_count} back UNTOUCHED (0ms · RoPE ${mbr.compose_ms}ms)`;
      } else {
        const ms = res.sync?.compose_ms !== undefined ? `${res.sync.compose_ms}ms` : "synced";
        statusLeft.textContent = `✓ Saved ${file.path} · Hot T2 patched (${ms})`;
      }
      await sdk.refreshState();
      if (activeTab === "preview") refreshPreview();
    } catch (err) {
      statusLeft.textContent = (file === currentFile && saveConflict.show(err, to)) || `Save error: ${err.message}`;
    }
  }

  async function exciseSelection() {
    if (!currentFile) return;
    const st = sdk.getState();
    const brick = currentFileBrick(st);
    if (!brick) {
      statusLeft.textContent = box ? "Load this file first, then hide lines of it." : "Mount this file before excising a selection from KV.";
      return;
    }
    const start = textarea.selectionStart;
    const end = textarea.selectionEnd;
    if (start === end) {
      statusLeft.textContent = box ? "Mark the lines first that the model shall not see." : "Select a span of text in the editor to excise from KV.";
      return;
    }
    try {
      const res = await sdk.kv.exciseMarked(currentFile.path, textarea);
      statusLeft.textContent = box ? res.notice : `✂ Excised ${res.removed_chars} chars from KV (${res.sync?.compose_ms ?? 0}ms). ${res.notice}`;
      statusLeft.title = res.more || "";
      await sdk.refreshState();
    } catch (err) {
      statusLeft.textContent = `${box ? "Not hidden" : "Excise failed"}: ${err.message}`;
    }
  }

  function refreshPreview() {
    const titleEl = container.querySelector("#preview-title");
    const theme = getCurrentStudioTheme();
    if (customPreviewHtml !== null) {
      titleEl.textContent = "Custom HTML Preview (WebMCP / Live)";
      previewFrame.srcdoc = wrapHtmlPreview(customPreviewHtml);
      return;
    }
    if (!currentFile) {
      titleEl.textContent = "Live Preview — open an .html or .md file";
      previewFrame.srcdoc = renderMarkdownToHtml("# KVDeck Studio Live Preview\nOpen any `.html` or `.md` file in the editor, or click **HTML Demo** to render live interactive UI right beside the chat.", theme);
      return;
    }
    const ext = (currentFile.path.split(".").pop() || "").toLowerCase();
    titleEl.textContent = `Preview: ${currentFile.path}`;
    if (ext === "html" || ext === "htm" || ext === "svg") {
      previewFrame.srcdoc = wrapHtmlPreview(textarea.value);
    } else {
      previewFrame.srcdoc = renderMarkdownToHtml(textarea.value, theme);
    }
  }

  function renderDiffAndT3(st) {
    const diffBox = container.querySelector("#ide-diff-box");
    if (!currentFile || textarea.value === currentFile.originalContent) {
      diffBox.innerHTML = `<span class="muted-label">No unsaved edits in current file.</span>`;
    } else {
      const diffLines = computeSimpleDiff(currentFile.originalContent, textarea.value);
      diffBox.innerHTML = diffLines
        .slice(0, 120)
        .map((d) => `<div class="${d.kind === "add" ? "diff-add" : "diff-del"}">${escHtml(d.text)}</div>`)
        .join("");
    }

    const t3List = container.querySelector("#ide-t3-list");
    const t3Bricks = (st?.activeBricks || []).filter((b) => b.tier === "T3");
    t3List.innerHTML = t3Bricks.length
      ? t3Bricks
          .map((b) => {
            const rem = Math.max(0, (b.ttl_turns || 2) - (b.age_turns || 0));
            return `
          <div class="t3-card">
            <div class="brick-card-top">
              <strong>${escHtml(b.title)}</strong>
              <span class="badge badge-warn">auto-pages in ${rem} turn(s)</span>
            </div>
            <div class="brick-card-meta" style="margin-top:6px;">
              <span>${b.tokens}t · tool: ${escHtml(b.tool_name || "tool")}</span>
              <span style="display:flex;gap:4px;">
                <button class="btn btn-xs btn-emerald" data-t3-pin="${escHtml(b.id)}">📌 Pin to T1</button>
                <button class="btn btn-xs" data-t3-evict="${escHtml(b.id)}">✕ Evict</button>
              </span>
            </div>
          </div>
        `;
          })
          .join("")
      : `<div class="muted-label">No active ephemeral T3 tool bricks.</div>`;

    t3List.querySelectorAll("[data-t3-pin]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.pin(btn.dataset.t3Pin, true);
        await sdk.refreshState();
      });
    });
    t3List.querySelectorAll("[data-t3-evict]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.evict(btn.dataset.t3Evict);
        await sdk.refreshState();
      });
    });

    const tombHost = container.querySelector("#ide-tombstones");
    const tombs = st?.t3Tombstones || [];
    tombHost.innerHTML = tombs.length
      ? tombs.map((t) => `<div class="audit-item">${escHtml(t)}</div>`).join("")
      : `<div class="muted-label">No superseded tombstones yet.</div>`;
  }

  function provBadge(prov) {
    const p = String(prov || "unavailable").toLowerCase();
    return `<span class="prov-tag prov-${escHtml(p)}">[${escHtml(p)}]</span>`;
  }

  function fmtGiB(mib) {
    if (mib === null || mib === undefined || Number.isNaN(Number(mib))) return "Unavailable";
    return `${(Number(mib) / 1024).toFixed(2)} GiB`;
  }

  function renderHoverReadout(seg) {
    const el = container.querySelector("#vram-hover-readout");
    if (!el) return;
    if (!seg) {
      el.innerHTML = `<span class="muted-label">Hover any memory bar segment for exact GiB, %, pages, tokens &amp; provenance.</span>`;
      return;
    }
    const gibStr = seg.gib !== null && seg.gib !== undefined ? `${Number(seg.gib).toFixed(2)} GiB` : "Unavailable";
    const pctStr = seg.pct !== null && seg.pct !== undefined ? `${Number(seg.pct).toFixed(1)}%` : "—";
    const pageStr = seg.pages !== null && seg.pages !== undefined ? ` · ${seg.pages}p` : "";
    const tokStr = seg.tokens !== null && seg.tokens !== undefined ? ` / ${seg.tokens.toLocaleString()}t` : "";
    el.innerHTML = `
      <span><strong>${escHtml(seg.label)}</strong> · ${escHtml(gibStr)} (${escHtml(pctStr)})${escHtml(pageStr)}${escHtml(tokStr)} ${provBadge(seg.provenance)}</span>
      <span class="muted-label">${escHtml(seg.note || "")}</span>
    `;
  }

  function renderKqlResults(st) {
    const host = container.querySelector("#kql-results-host");
    const badge = container.querySelector("#kql-status-badge");
    if (!host) return;
    const offloadSupported = Boolean(st?.vramMap?.offload_capabilities?.supports_kv_offload);
    const offloadReason = st?.vramMap?.offload_capabilities?.reason || "Awaiting Helios M2 offload API";

    if (kqlMode === "coverage") {
      if (!lastCoverageReport) {
        host.innerHTML = `<div class="muted-label">Loading receipt coverage…</div>`;
        return;
      }
      const cov = lastCoverageReport;
      if (badge) badge.textContent = `${cov.mapped_count}/${cov.total_receipts} mapped`;
      const unmapped = cov.unmapped_files || [];
      const variants = Object.entries(cov.schema_variants || {})
        .map(([k, v]) => `<span class="badge">${escHtml(k)}: ${v}</span>`)
        .join(" ");
      host.innerHTML = `
        <div style="margin-bottom:6px;display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <span class="badge badge-emerald">Mapped: ${cov.mapped_count}</span>
          <span class="badge ${cov.unmapped_count ? "badge-warn" : ""}">Unmapped: ${cov.unmapped_count}</span>
          ${variants}
        </div>
        ${
          unmapped.length
            ? `<table class="kql-table"><thead><tr><th>Unmapped Receipt</th><th>Variant</th><th>Reason</th></tr></thead><tbody>${unmapped
                .map(
                  (u) =>
                    `<tr><td>${escHtml(u.source_path)}</td><td>${escHtml(u.schema_variant)}</td><td>${escHtml(u.reason || "")}</td></tr>`
                )
                .join("")}</tbody></table>`
            : `<div class="muted-label">All ${cov.total_receipts} visible receipts mapped cleanly!</div>`
        }
      `;
      return;
    }

    if (!lastKqlResult) {
      return;
    }
    if (!lastKqlResult.ok) {
      if (badge) badge.textContent = "Error";
      host.innerHTML = `<div class="badge badge-danger">${escHtml(lastKqlResult.error || "Query failed")}</div>`;
      return;
    }
    const rows = lastKqlResult.rows || [];
    const fromTbl = lastKqlResult.plan?.from || "bricks";
    if (badge) {
      badge.textContent = `${rows.length} rows · ${lastKqlResult.elapsed_ms ?? 0}ms`;
    }
    if (!rows.length) {
      host.innerHTML = `<div class="muted-label">0 rows matched <code>${escHtml(lastKqlQuery)}</code>.</div>`;
      return;
    }

    const isAgg = Boolean((lastKqlResult.plan?.agg || []).length || (lastKqlResult.plan?.group_by || []).length);
    let cols;
    if (isAgg) {
      cols = Object.keys(rows[0]);
    } else if (fromTbl === "benchmarks") {
      cols = ["suite", "arm", "n", "seed", "pass_rate", "mean_gen", "max_gen", "cutoffs", "compose_ms", "ttft_ms", "source_path"];
    } else if (fromTbl === "bricks" || fromTbl === "residency") {
      cols = ["id", "title", "tier", "residency", "tokens", "pages", "path"];
    } else {
      cols = Object.keys(rows[0]).slice(0, 8);
    }

    const fmtCell = (c, v) => {
      if (v === null || v === undefined) return "—";
      if (c === "pass_rate" && typeof v === "number") return `${(v * 100).toFixed(1)}%`;
      if (c === "mean_gen" && typeof v === "number") return Math.round(v).toLocaleString();
      if (c === "residency") return `<span class="badge badge-res">${escHtml(v)}</span>`;
      if (c === "cutoffs" && Number(v) > 0) return `<span class="badge badge-danger">${escHtml(v)}</span>`;
      return escHtml(v);
    };

    const actionHeader = !isAgg && (fromTbl === "benchmarks" || fromTbl === "bricks" || fromTbl === "residency") ? "<th>Actions</th>" : "";
    const bodyHtml = rows
      .map((r) => {
        const tds = cols.map((c) => `<td>${fmtCell(c, r[c])}</td>`).join("");
        let actTd = "";
        if (!isAgg && fromTbl === "benchmarks") {
          const sp = r.source_path || "";
          actTd = `<td><div class="kql-actions">
            <button class="btn btn-xs btn-accent" data-kql-mount-id="${escHtml(r.id)}" title="Mount receipt file via kv.apply_ids">Mount</button>
            ${sp ? `<button class="btn btn-xs" data-kql-subdoc="${escHtml(sp)}" title="Mount a specific task/slice without truncation">Slice</button>` : ""}
          </div></td>`;
        } else if (!isAgg && (fromTbl === "bricks" || fromTbl === "residency")) {
          const bid = r.id || "";
          const resState = String(r.residency || "TEXT_ONLY");
          const isActive = resState === "VRAM_ACTIVE";
          const canReload = resState === "RAM_WARM" || resState === "NVME_COLD";
          actTd = `<td><div class="kql-actions">
            ${
              isActive
                ? `<button class="btn btn-xs" data-kql-evict="${escHtml(bid)}" title="Evict to Vault">Evict</button>`
                : `<button class="btn btn-xs btn-accent" data-kql-mount-id="${escHtml(bid)}" title="Mount brick">Mount</button>`
            }
            <button class="btn btn-xs" data-kql-offload-ram="${escHtml(bid)}" ${offloadSupported ? "" : "disabled"} title="${escHtml(offloadSupported ? "Offload brick to Host RAM (RAM_WARM)" : offloadReason)}">→RAM</button>
            <button class="btn btn-xs" data-kql-offload-nvme="${escHtml(bid)}" ${offloadSupported ? "" : "disabled"} title="${escHtml(offloadSupported ? "Offload immutable brick to NVMe (NVME_COLD)" : offloadReason)}">→NVMe</button>
            ${
              canReload
                ? `<button class="btn btn-xs btn-emerald" data-kql-reload="${escHtml(bid)}" ${offloadSupported ? "" : "disabled"} title="${escHtml(offloadSupported ? "Reload brick back into VRAM" : offloadReason)}">Reload</button>`
                : ""
            }
          </div></td>`;
        }
        return `<tr>${actTd}${tds}</tr>`;
      })
      .join("");

    host.innerHTML = `
      <table class="kql-table">
        <thead><tr>${actionHeader}${cols.map((c) => `<th>${escHtml(c)}</th>`).join("")}</tr></thead>
        <tbody>${bodyHtml}</tbody>
      </table>
    `;

    const refreshKqlAfterAction = async () => {
      await sdk.refreshState();
      if (kqlMode === "query" && lastKqlQuery) {
        await runKqlQuery(lastKqlQuery);
      }
    };

    host.querySelectorAll("[data-kql-mount-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.applyIds({ action: "mount", ids: [btn.dataset.kqlMountId], tier: "T1" });
        await refreshKqlAfterAction();
      });
    });
    host.querySelectorAll("[data-kql-evict]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.applyIds({ action: "evict", ids: [btn.dataset.kqlEvict] });
        await refreshKqlAfterAction();
      });
    });
    host.querySelectorAll("[data-kql-subdoc]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const promptFn = typeof window.KVLinkStudioPrompt === "function" ? window.KVLinkStudioPrompt : null;
        const sliceKey = promptFn
          ? await promptFn({
              title: "Mount Sub-Document Slice",
              label: `Slice/task key inside ${btn.dataset.kqlSubdoc}`,
              placeholder: "e.g. django-17087 or summary",
              confirmLabel: "Mount Slice",
            })
          : "";
        if (!sliceKey) return;
        await sdk.kv.mountSubdoc({ path: btn.dataset.kqlSubdoc, sliceKey, tier: "T1" });
        await refreshKqlAfterAction();
      });
    });
    host.querySelectorAll("[data-kql-offload-ram]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.applyIds({ action: "offload", ids: [btn.dataset.kqlOffloadRam], target: "ram", immutable: true });
        await refreshKqlAfterAction();
      });
    });
    host.querySelectorAll("[data-kql-offload-nvme]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.applyIds({ action: "offload", ids: [btn.dataset.kqlOffloadNvme], target: "nvme", immutable: true });
        await refreshKqlAfterAction();
      });
    });
    host.querySelectorAll("[data-kql-reload]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.applyIds({ action: "reload", ids: [btn.dataset.kqlReload] });
        await refreshKqlAfterAction();
      });
    });
  }

  async function runKqlQuery(kqlStr) {
    if (kqlStr === "__coverage__") {
      kqlMode = "coverage";
      try {
        lastCoverageReport = await sdk.catalog.coverage();
      } catch (err) {
        lastCoverageReport = null;
        const host = container.querySelector("#kql-results-host");
        if (host) host.innerHTML = `<div class="badge badge-danger">${escHtml(err.message)}</div>`;
        return;
      }
      renderKqlResults(sdk.getState());
      return;
    }
    kqlMode = "query";
    lastKqlQuery = String(kqlStr || "").trim();
    const inp = container.querySelector("#kql-input");
    if (inp) inp.value = lastKqlQuery;
    try {
      lastKqlResult = await sdk.catalog.query({ kql: lastKqlQuery });
    } catch (err) {
      lastKqlResult = { ok: false, error: err.message };
    }
    renderKqlResults(sdk.getState());
  }

  function renderKVInspector(st) {
    const vramEl = container.querySelector("#vram-graph-body");
    const vm = st?.vramMap || {};
    const gpu = vm.gpu || {};
    const prov = vm.provenance || {};
    const gpuSegs = vm.segments?.gpu_bar || [];
    const hostRam = vm.host_ram || {};
    const ramSegs = hostRam.segments || vm.segments?.host_ram_bar || [];
    const cg = vm.helios_cgroup || {};
    const nvme = vm.nvme || {};
    const offloadCaps = vm.offload_capabilities || {};
    const snapSlots = vm.snapshot_slots || {};

    const segClassMap = {
      weights: "vram-weights",
      snapshot_backing: "vram-snapshot",
      cached_kv: "vram-cached",
      active_inflight: "vram-inflight",
      free_kv: "vram-kv-free",
      runtime_unaccounted: "vram-runtime",
      engram_ple: "ram-engram",
      helios_host_cache: "ram-host-cache",
      states_in_memory: "ram-states",
      os_other: "ram-os",
      available_offload: "ram-offload",
      safety_floor: "ram-floor",
    };

    const allHoverSegs = [];
    const registerSeg = (seg) => {
      const idx = allHoverSegs.length;
      allHoverSegs.push(seg);
      return idx;
    };

    // Bar 1: GPU 0 VRAM & Arena
    const maskHomePath = (raw) => {
      const s = String(raw || "").trim();
      if (!s) return "NVMe Storage";
      return s.replace(/^\/(?:home|Users)\/[^/]+(?=\/|$)/, "~");
    };
    const gpuAvailable = gpu.total_mib !== null && gpu.total_mib !== undefined;
    const cgAvail = cg.used_mib !== null && cg.used_mib !== undefined;
    const nvmeAvail = nvme.total_gib !== null && nvme.total_gib !== undefined;
    const backendOfflineCalm = !gpuAvailable && !cgAvail;
    const gpuHdrRight = gpuAvailable
      ? `${fmtGiB(gpu.used_mib)} / ${fmtGiB(gpu.total_mib)} (${gpu.util_pct ?? 0}% util) ${provBadge(gpu.provenance)}`
      : backendOfflineCalm
      ? `Offline`
      : `Unavailable ${provBadge("unavailable")}`;
    const snapText =
      snapSlots.capacity !== null && snapSlots.capacity !== undefined
        ? `${snapSlots.free} / ${snapSlots.capacity} free`
        : backendOfflineCalm
        ? "—"
        : "Unavailable";

    const gpuBarHtml = gpuSegs.length
      ? gpuSegs
          .map((s) => {
            const idx = registerSeg(s);
            const w = s.pct !== null && s.pct !== undefined ? s.pct : 0;
            const tip = `${s.label}: ${s.gib !== null && s.gib !== undefined ? `${s.gib} GiB` : "Unavailable"} (${s.pct ?? "—"}%) [${s.provenance}]${s.pages !== null && s.pages !== undefined ? ` · ${s.pages}p` : ""}`;
            return `<div class="vram-seg ${segClassMap[s.id] || "vram-kv-free"}" data-seg-idx="${idx}" style="width:${w.toFixed(2)}%" title="${escHtml(tip)}"></div>`;
          })
          .join("")
      : `<div class="muted-label" style="padding:2px 6px;font-size:10.5px;">${backendOfflineCalm ? "Awaiting live backend telemetry" : "GPU VRAM telemetry unavailable"}</div>`;

    const gpuLegendHtml = gpuSegs
      .map(
        (s) =>
          `<span class="legend-item"><span class="legend-swatch ${segClassMap[s.id] || "vram-kv-free"}"></span>${escHtml(s.label)}: ${s.gib !== null && s.gib !== undefined ? `${s.gib} GiB` : "N/A"} ${provBadge(s.provenance)}</span>`
      )
      .join("");

    // Bar 2: Helios Cgroup mini-bar + Host DDR5 RAM with the red dashed safety floor
    const cgPct = cgAvail && cg.cap_mib ? Math.min(100, (cg.used_mib / cg.cap_mib) * 100) : 0;
    const cgSwapStr = cg.swap_cap_bytes === 0 ? "swap=0" : cg.swap_cap_bytes !== null && cg.swap_cap_bytes !== undefined ? `swap=${cg.swap_cap_bytes}` : "swap=?";
    const cgSegIdx = registerSeg({
      label: "Helios Linux Cgroup",
      gib: cgAvail ? Number((cg.used_mib / 1024).toFixed(2)) : null,
      pct: cgAvail && cg.cap_mib ? Number(cgPct.toFixed(1)) : null,
      provenance: cg.provenance || "unavailable",
      note: cgAvail ? `pid=${cg.pid} · cap=${cg.cap_mib ? fmtGiB(cg.cap_mib) : "unlimited"} · ${cgSwapStr}` : "Helios process cgroup not detected in /proc",
    });

    const ramTotalMib = hostRam.total_mib || null;
    const floorMib = hostRam.safety_floor_mib || null;
    const floorText = floorMib ? `${Number((floorMib / 1024).toFixed(1))} GiB ` : "";
    const floorLeftPct = ramTotalMib && floorMib ? Math.max(0, Math.min(100, ((ramTotalMib - floorMib) / ramTotalMib) * 100)) : null;
    const ramBarHtml = ramSegs.length
      ? ramSegs
          .map((s) => {
            const idx = registerSeg(s);
            const w = s.pct !== null && s.pct !== undefined ? s.pct : 0;
            const tip = `${s.label}: ${s.gib ?? "N/A"} GiB (${s.pct ?? "—"}%) [${s.provenance}]`;
            return `<div class="vram-seg ${segClassMap[s.id] || "ram-os"}" data-seg-idx="${idx}" style="width:${w.toFixed(2)}%" title="${escHtml(tip)}"></div>`;
          })
          .join("") + (floorLeftPct === null ? "" : `<div class="ram-floor-marker" style="left:${floorLeftPct.toFixed(2)}%" title="${floorText}Host RAM Safety Floor"></div>`)
      : `<div class="muted-label" style="padding:2px 6px;font-size:10.5px;">Host RAM telemetry unavailable</div>`;

    const ramLegendHtml = ramSegs
      .map(
        (s) =>
          `<span class="legend-item"><span class="legend-swatch ${segClassMap[s.id] || "ram-os"}"></span>${escHtml(s.label)}: ${s.gib ?? "N/A"} GiB ${provBadge(s.provenance)}</span>`
      )
      .join("");

    // Bar 3: Configured NVMe & Rolling 24h TBW Guardrail (with $HOME -> ~/ privacy masking)
    const nvmeDisplayPath = maskHomePath(nvme.path);
    const nvmeUsedPct = nvmeAvail ? Math.min(100, Math.max(0, nvme.used_pct || 0)) : 0;
    const nvmeFreePct = nvmeAvail ? Math.max(0, 100 - nvmeUsedPct) : 0;
    const nvmeUsedIdx = registerSeg({
      label: `NVMe Used (${nvmeDisplayPath})`,
      gib: nvme.used_gib,
      pct: nvmeUsedPct,
      provenance: nvme.provenance || "unavailable",
      note: "Existing weights, datasets & builds on array",
    });
    const nvmeFreeIdx = registerSeg({
      label: `NVMe Free (${nvmeDisplayPath})`,
      gib: nvme.free_gib,
      pct: nvmeFreePct,
      provenance: nvme.provenance || "unavailable",
      note: `24h TBW budget: ${nvme.tbw_24h_gb ?? 0} / ${nvme.tbw_24h_cap_gb ?? 20} GB · immutable-only spill`,
    });

    const offlineNoticeHtml = backendOfflineCalm
      ? `<div class="vram-offline-notice" role="status"><span><strong>Inference backend offline</strong> — GPU VRAM, KV Arena, Snapshot Slots &amp; Helios Cgroup metrics will populate once connected.</span><span class="badge">Host RAM &amp; NVMe live</span></div>`
      : "";

    vramEl.innerHTML = `
      ${offlineNoticeHtml}
      <!-- Bar 1: GPU 0 VRAM & Arena -->
      <div class="tier-bar-block">
        <div class="tier-bar-hdr">
          <span><strong>Bar 1 · ${escHtml(gpu.name || "GPU 0 VRAM & KV Arena")}</strong></span>
          <span class="muted-label">${gpuHdrRight}</span>
        </div>
        <div class="vram-bar">${gpuBarHtml}</div>
        <div class="bar-legend">${gpuLegendHtml}</div>
        ${vm.where ? `<div class="muted-label vram-where">${escHtml(vm.where)}</div>` : ""}
        <div class="vram-stats-grid">
          <div class="vram-stat"><div class="vram-stat-label">Active Bus Subset</div><div class="vram-stat-val">${fmtGiB(vm.active_mounted_bus_mib)}</div></div>
          <div class="vram-stat"><div class="vram-stat-label">KV Arena</div><div class="vram-stat-val">${vm.kv_arena_mib != null ? `${fmtGiB(vm.kv_arena_mib)} ${provBadge(prov.arena)}` : "—"}</div></div>
          <div class="vram-stat"><div class="vram-stat-label">Snapshot Slots</div><div class="vram-stat-val">${escHtml(snapText)}${snapSlots.capacity != null ? ` ${provBadge(snapSlots.provenance)}` : ""}</div></div>
          <div class="vram-stat"><div class="vram-stat-label">Active Requests</div><div class="vram-stat-val">${vm.active_requests ?? "—"}</div></div>
        </div>
        ${renderSharedVramChipsHtml(st)}
        <div id="kv-conservation-sparkline-host"></div>
      </div>

      <!-- Bar 2: Host DDR5 RAM & Helios Cgroup -->
      <div class="tier-bar-block">
        <div class="tier-bar-hdr">
          <span><strong>Bar 2 · Host DDR5 RAM &amp; Helios Cgroup</strong></span>
          <span class="muted-label">${ramTotalMib ? `Avail ${fmtGiB(hostRam.available_mib)} / ${fmtGiB(ramTotalMib)} · Offload Headroom ${fmtGiB(hostRam.available_for_offload_mib)}` : "Unavailable"} ${provBadge(hostRam.provenance)}</span>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:10.5px;margin-top:4px;color:var(--text-dim);">
          <span>Helios Cgroup (${escHtml(cgSwapStr)})${cgAvail ? ` ${provBadge(cg.provenance)}` : ""}</span>
          <span>${cgAvail ? `${fmtGiB(cg.used_mib)} / ${cg.cap_mib ? fmtGiB(cg.cap_mib) : "unlimited"}` : "—"}</span>
        </div>
        <div class="vram-bar vram-bar-mini">
          <div class="vram-seg cgroup-used" data-seg-idx="${cgSegIdx}" style="width:${cgPct.toFixed(2)}%" title="Helios Cgroup memory.current / memory.max"></div>
        </div>
        <div class="vram-bar">${ramBarHtml}</div>
        <div class="bar-legend">${ramLegendHtml} <span class="legend-item" style="color:var(--danger);">┆ ${floorText}Safety Floor</span></div>
      </div>

      <!-- Bar 3: Configured NVMe & TBW Guardrail -->
      <div class="tier-bar-block">
        <div class="tier-bar-hdr">
          <span><strong>Bar 3 · ${escHtml(nvmeDisplayPath)} NVMe &amp; TBW Guardrail</strong></span>
          <span class="muted-label">${nvmeAvail ? `${nvme.free_gib} GiB free / ${nvme.total_gib} GiB (${nvme.used_pct}% used)` : "Unavailable"} ${provBadge(nvme.provenance)}</span>
        </div>
        <div class="vram-bar vram-bar-mini">
          <div class="vram-seg nvme-used" data-seg-idx="${nvmeUsedIdx}" style="width:${nvmeUsedPct.toFixed(2)}%" title="NVMe Used"></div>
          <div class="vram-seg nvme-free" data-seg-idx="${nvmeFreeIdx}" style="width:${nvmeFreePct.toFixed(2)}%" title="NVMe Free"></div>
        </div>
        <div class="offload-status-row">
          <span class="muted-label">24h TBW: <strong>${nvme.tbw_24h_gb ?? 0} / ${nvme.tbw_24h_cap_gb ?? 20} GB</strong> ${provBadge(nvme.tbw_provenance)} · immutable-only spill</span>
          <span class="badge ${offloadCaps.supports_kv_offload ? "badge-emerald" : "badge-warn"}" title="${escHtml(offloadCaps.reason || "")}">
            ${
              offloadCaps.supports_kv_offload
                ? (offloadCaps.nvme_cold_supported ? "✓ RAM_WARM / NVME_COLD Ready" : "✓ VRAM↔RAM Ready · Auto Spill OFF · Manual Read-Only Libraries Ready")
                : "⏳ RAM_WARM / NVME_COLD awaits Helios brick export API"
            }
          </span>
        </div>
      </div>
    `;

    vramEl.querySelectorAll("[data-seg-idx]").forEach((segEl) => {
      segEl.addEventListener("mouseenter", () => {
        const seg = allHoverSegs[Number(segEl.dataset.segIdx)];
        renderHoverReadout(seg);
      });
    });

    renderConservationSparkline(vramEl.querySelector("#kv-conservation-sparkline-host"), vm, st);
    sigkvCtrl?.render(st);

    renderKvWaterfallCard();
    if (!kvPerfSnap && !kvPerfLoading) {
      loadKvWaterfallTelemetry();
    }
    renderPinnedLibrariesCard();
    if (!pinnedLibsState && !pinnedLibsLoading) {
      loadPinnedLibraries();
    }
    if (st?.headroomStaged) {
      headroomState = st.headroomStaged;
    }
    renderMemSearchCard();
    renderHeadroomDrawer(st);

    if (lastKqlResult || kqlMode === "coverage") {
      renderKqlResults(st);
    }

    renderVirtualAddressRuler(container.querySelector("#kv-addr-ruler-host"), st, {
      onSelectBrick: (seg) => {
        const info = st?.brickPageMap?.[seg.id];
        if (info?.page_spans?.length) {
          highlightedPages = new Set(info.page_spans.map((s) => s.page_index));
          const first = info.page_spans[0];
          selectedPageDetail = {
            brickId: seg.id,
            pageIndex: first.page_index,
            c0: Number(first.char_start),
            c1: Number(first.char_end),
            l0: Number(first.line_start),
            l1: Number(first.line_end),
            preview: first.preview || "",
            textHash: first.text_hash || "",
          };
          renderKVInspector(sdk.getState());
        }
      },
    });

    const expEl = container.querySelector("#kv-page-explorer");
    const pageMap = st?.brickPageMap || {};
    const bricks = st?.activeBricks || [];
    if (!bricks.length) {
      expEl.innerHTML = `<div class="muted-label">Mount files and click ⚡ Sync KV to inspect real 64-token GPU pages.</div>`;
      return;
    }
    expEl.innerHTML = bricks
      .map((b) => {
        const info = pageMap[b.id];
        const spans = info?.page_spans || [];
        const cells = spans.length
          ? spans
              .map((sp) => {
                const isSel = highlightedPages.has(sp.page_index);
                return `<button class="page-cell ${escHtml(b.tier)} ${isSel ? "selected" : ""}" data-brick="${escHtml(b.id)}" data-page="${sp.page_index}" data-c0="${sp.char_start}" data-c1="${sp.char_end}" data-l0="${sp.line_start}" data-l1="${sp.line_end}" title="Page #${sp.page_index} (L${sp.line_start}..L${sp.line_end})">P${sp.page_index}</button>`;
              })
              .join("")
          : `<span class="muted-label">Not yet synced to GPU (click ⚡ Sync KV)</span>`;

        const detailHtml =
          selectedPageDetail && selectedPageDetail.brickId === b.id
            ? (() => {
                const hasAuthOffsets = Boolean(selectedPageDetail.authoritative && Number.isInteger(Number(b.rev)));
                const exciseBtn =
                  b.tier !== "T0"
                    ? hasAuthOffsets
                      ? `<button class="btn btn-xs btn-danger" data-excise-page="${escHtml(b.id)}" data-c0="${selectedPageDetail.c0}" data-c1="${selectedPageDetail.c1}" data-rev="${Number(b.rev)}" data-hash="${escHtml(selectedPageDetail.textHash)}" data-auth="1">✂ Excise Page</button>`
                      : `<button class="btn btn-xs" disabled title="Exact authoritative page offsets required before excising">Waiting for page offsets</button>`
                    : "";
                return `
            <div class="page-detail-box">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span>Page #${selectedPageDetail.pageIndex} · ${hasAuthOffsets ? "Exact" : "Estimated"} Lines ${selectedPageDetail.l0}–${selectedPageDetail.l1} · chars ${selectedPageDetail.c0}..${selectedPageDetail.c1}</span>
                <span style="display:flex;gap:4px;">
                  ${b.file ? `<button class="btn btn-xs" data-jump-file="${escHtml(b.file)}" data-l0="${selectedPageDetail.l0}" data-l1="${selectedPageDetail.l1}">Jump to Lines</button>` : ""}
                  ${exciseBtn}
                </span>
              </div>
              <div class="muted-label" style="margin-top:4px;">${escHtml(selectedPageDetail.preview)}</div>
            </div>
          `;
              })()
            : "";

        return `
          <div class="page-brick-block">
            <div class="brick-card-top">
              <strong>${escHtml(b.title)}</strong>
              <span style="display:flex;gap:4px;align-items:center;">
                <span class="badge badge-res">${escHtml(b.residency || "VRAM_ACTIVE")}</span>
                <span class="badge badge-${escHtml(b.tier)}">${escHtml(b.tier)} · ${info ? `${info.pages}p / ${info.tokens}t` : `${b.tokens}t`}</span>
              </span>
            </div>
            <div class="page-grid">${cells}</div>
            ${detailHtml}
          </div>
        `;
      })
      .join("");

    expEl.querySelectorAll(".page-cell").forEach((cell) => {
      cell.addEventListener("click", () => {
        const bid = cell.dataset.brick;
        const pIdx = Number(cell.dataset.page);
        const sp = (pageMap[bid]?.page_spans || []).find((s) => s.page_index === pIdx);
        highlightedPages = new Set([pIdx]);
        selectedPageDetail = {
          brickId: bid,
          pageIndex: pIdx,
          c0: Number(cell.dataset.c0),
          c1: Number(cell.dataset.c1),
          l0: Number(cell.dataset.l0),
          l1: Number(cell.dataset.l1),
          preview: sp?.preview || "",
          textHash: sp?.text_hash || "",
          authoritative: Boolean(sp?.authoritative === true && pageMap[bid]?.page_spans_authoritative === true),
        };
        renderKVInspector(sdk.getState());
      });
    });

    expEl.querySelectorAll("[data-jump-file]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await openFile(btn.dataset.jumpFile);
        sdk.ui.openTab("editor");
        showLines({ startLine: Number(btn.dataset.l0), endLine: Number(btn.dataset.l1), label: "KV Page" });
      });
    });

    expEl.querySelectorAll("[data-excise-page]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (btn.dataset.auth !== "1") {
          sdk.ui.emitLocal("toast", { message: "Excise Page blocked: waiting for authoritative page offsets" });
          return;
        }
        await sdk.kv.exciseRange(btn.dataset.excisePage, Number(btn.dataset.c0), Number(btn.dataset.c1), Number(btn.dataset.rev), btn.dataset.hash);
        selectedPageDetail = null;
        await sdk.refreshState();
      });
    });
  }

  // ---------------------------------------------------------------------------
  // Tab 5: Split Swarm Multi-View Compare Panel
  // ---------------------------------------------------------------------------

  function formatSwarmResponseHtml(rawText) {
    const lines = String(rawText || "").split("\n");
    const out = [];
    let inCode = false;
    for (const ln of lines) {
      if (ln.trim().startsWith("```")) {
        out.push(inCode ? "</code></pre>" : "<pre><code>");
        inCode = !inCode;
        continue;
      }
      if (inCode) {
        out.push(`${escHtml(ln)}\n`);
        continue;
      }
      if (!ln.trim()) continue;
      const fmt = escHtml(ln)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      out.push(`<p>${fmt}</p>`);
    }
    if (inCode) out.push("</code></pre>");
    return out.join("") || `<span class="muted-label">(empty response)</span>`;
  }

  function mountedNonT0Bricks(st) {
    return (st?.activeBricks || []).filter((b) => b.tier !== "T0" && b.id !== "t0_repo_anchor");
  }

  async function refreshSwarmPlan({ force = false, silent = false } = {}) {
    const st = sdk.getState();
    const nonT0 = mountedNonT0Bricks(st);
    const planKey = `${swarmPreset}:${nonT0.map((b) => `${b.id}:${b.tier}:${b.tokens}`).join(",")}`;
    if (!force && swarmPlan && swarmLastPlanKey === planKey) {
      renderSwarmPanel(st);
      return;
    }
    swarmLastPlanKey = planKey;
    if (nonT0.length < 2) {
      swarmPlan = { ok: true, preset: swarmPreset, mounted_count: nonT0.length, lanes: [] };
      renderSwarmPanel(st);
      return;
    }
    try {
      swarmError = null;
      swarmPlan = await sdk.swarm.plan({ preset: swarmPreset });
    } catch (err) {
      if (!silent) swarmError = err.message || String(err);
    }
    renderSwarmPanel(sdk.getState());
  }

  async function runParallelSwarm() {
    if (swarmRunning) return;
    const promptEl = container.querySelector("#swarm-prompt-input");
    const prompt = String(promptEl?.value || "").trim();
    if (!prompt) {
      swarmError = "Enter a prompt before running Parallel Swarm.";
      renderSwarmPanel(sdk.getState());
      promptEl?.focus();
      return;
    }
    await refreshSwarmPlan({ force: true, silent: false });
    const lanes = swarmPlan?.lanes || [];
    if (!lanes.length) {
      swarmError = "Mount at least 2 files from the left tree before running Split Swarm.";
      renderSwarmPanel(sdk.getState());
      return;
    }
    swarmRunning = true;
    swarmError = null;
    swarmGanttCtrl.beginPending(lanes, swarmPreset);
    renderSwarmPanel(sdk.getState());
    try {
      swarmRun = await sdk.swarm.fanout({
        prompt,
        lanes,
        maxTokens: 65536,
        preset: swarmPreset,
      });
      if (swarmRun?.gantt) {
        swarmGanttCtrl.hydrate(swarmRun.gantt);
      }
      await sdk.refreshState();
    } catch (err) {
      swarmError = err.message || String(err);
    } finally {
      swarmRunning = false;
      renderSwarmPanel(sdk.getState());
    }
  }

  function renderSwarmPanel(st) {
    const grid = container.querySelector("#swarm-grid");
    const badge = container.querySelector("#swarm-status-badge");
    const runBtn = container.querySelector("#swarm-btn-run");
    const presetSel = container.querySelector("#swarm-preset-select");
    if (!grid) return;

    if (presetSel && presetSel.value !== swarmPreset) {
      presetSel.value = swarmPreset;
    }
    if (!swarmRun && st?.lastSwarmRun) {
      swarmRun = st.lastSwarmRun;
    }
    if (!swarmRunning) {
      swarmGanttCtrl.hydrate(st?.lastSwarmGantt || swarmRun?.gantt || null);
    }

    const nonT0 = mountedNonT0Bricks(st);
    const hasResults = Boolean(swarmRun && Array.isArray(swarmRun.lanes) && swarmRun.lanes.length);

    if (runBtn) {
      runBtn.disabled = swarmRunning || nonT0.length < 2;
      runBtn.textContent = swarmRunning ? "⏳ Running Swarm…" : "⚡ Run Parallel Swarm";
    }
    if (badge) {
      if (swarmRunning) {
        badge.textContent = "Running parallel lanes…";
        badge.className = "badge badge-warn";
      } else if (swarmError) {
        badge.textContent = "Error";
        badge.className = "badge badge-danger";
      } else if (hasResults) {
        badge.textContent = `${swarmRun.lanes.length} lanes · ${swarmRun.wall_ms ?? 0}ms wall · 64k floor`;
        badge.className = "badge badge-emerald";
      } else {
        badge.textContent = `${nonT0.length} brick(s) mounted · 64k floor`;
        badge.className = "badge";
      }
    }

    if (nonT0.length < 2 && !hasResults) {
      grid.className = "swarm-grid swarm-grid-single";
      grid.innerHTML = `
        <div class="swarm-empty-card">
          <h4>⑂ Split Swarm Multi-View Compare</h4>
          <p class="muted-label">
            Mount <strong>2 or more files</strong> on the active GPU KV bus to fan out parallel KV views
            (<code>Full · Rank-1 Last</code>, <code>Full · Rank-2 Last</code>, <code>Trim · Top-4 Signal</code>,
            <code>4-Way Reorder</code>, or <code>DPO Scale A/B</code>) in &lt;1 ms per view.
          </p>
          <div class="swarm-empty-actions">
            <span class="chip">Click <code>+</code> next to 2+ files in the left Files tree</span>
            <button id="swarm-hint-focus-files" class="btn btn-xs btn-accent" type="button">📂 Focus Files Tree</button>
          </div>
        </div>
      `;
      grid.querySelector("#swarm-hint-focus-files")?.addEventListener("click", () => {
        const filesTab = document.querySelector('.rail-tab[data-rail="files"]');
        if (filesTab) filesTab.click();
        const filterInput = document.querySelector("#file-filter");
        if (filterInput) filterInput.focus();
        sdk.ui.emitLocal("toast", { message: "Click + beside 2+ files in the left Files tree to populate Split Swarm lanes." });
      });
      return;
    }

    const errHtml = swarmError ? `<div class="swarm-error-banner">${escHtml(swarmError)}</div>` : "";
    const showRun = hasResults && (!swarmPlan || swarmRun.preset === swarmPreset || swarmRun.lanes.length > 0);
    const planLanes = swarmPlan?.lanes || [];
    const cardsSource = showRun && swarmRun ? swarmRun.lanes : planLanes;

    if (!cardsSource.length) {
      grid.className = "swarm-grid swarm-grid-single";
      grid.innerHTML = `${errHtml}<div class="muted-label">Click ↻ Refresh Plan to compute multi-view KV lanes.</div>`;
      return;
    }

    grid.className = `swarm-grid swarm-cols-${Math.min(4, Math.max(2, cardsSource.length))}`;
    const isResultMode = Boolean(showRun && swarmRun);

    const cardsHtml = cardsSource
      .map((lane) => {
        const titles = lane.titles || lane.brick_ids || [];
        const chipsHtml = titles
          .map((t, idx) => {
            const isTail = idx === titles.length - 1;
            return `<span class="swarm-chip ${isTail ? "swarm-chip-hot" : ""}" title="${escHtml(isTail ? "Hot Tail Slot (Engine Law #8)" : "Mounted KV Brick")}">${isTail ? "🔥 " : ""}${escHtml(t)}</span>`;
          })
          .join("");

        const trimmedBadge =
          Number(lane.trimmed_count || 0) > 0
            ? `<span class="badge badge-emerald" title="Instant non-compacting KV trim">-${Number(lane.token_savings_pct || 0).toFixed(1)}% trimmed (${lane.trimmed_count})</span>`
            : "";
        const dpoBadge = `<span class="badge" title="Gate-1 bit-exact DPO scale">DPO ${Number(lane.dpo_scale ?? 0.35).toFixed(2)}</span>`;
        const storyTimeBadge =
          lane.sort_mode === "story_time"
            ? `<span class="badge badge-T1" title="Chronological story_time ordering">🕒 story_time</span>`
            : "";
        const povBadge = lane.pov_filter
          ? `<span class="badge badge-T0" title="Filtered to single POV subset">👤 POV: ${escHtml(lane.pov_filter)}</span>`
          : "";
        const blindBadge =
          lane.view_horizon_rank !== null && lane.view_horizon_rank !== undefined
            ? `<span class="badge badge-danger" title="Fail-closed CallerView knowledge horizon${lane.strip_summaries ? " · synopses stripped" : ""}">🛡️ Blind ≤ Rank ${escHtml(lane.view_horizon_rank)}${lane.strip_summaries ? " · No Synopses" : ""}</span>`
            : "";
        const editorialBadges = `${storyTimeBadge}${povBadge}${blindBadge}`;

        if (!isResultMode) {
          return `
            <article class="swarm-card" data-lane-id="${escHtml(lane.id)}">
              <div class="swarm-card-hdr">
                <div class="swarm-card-title">${escHtml(lane.label)}</div>
                <div class="swarm-card-badges">
                  ${editorialBadges}
                  ${trimmedBadge}
                  ${dpoBadge}
                  <span class="badge badge-T1">~${Number(lane.est_compose_ms ?? 0).toFixed(2)}ms</span>
                  <span class="badge">${Number(lane.total_tokens || 0).toLocaleString()}t</span>
                </div>
              </div>
              <div class="swarm-chips-label muted-label">Ordered KV Bus (${titles.length} bricks · tail hot):</div>
              <div class="swarm-chips">${chipsHtml || `<span class="muted-label">No bricks</span>`}</div>
            </article>
          `;
        }

        const isPromoted = swarmRun.promoted_lane_id === lane.id;
        const loopStr = lane.p_loop !== null && lane.p_loop !== undefined ? `p_loop ${Number(lane.p_loop).toFixed(2)}` : "p_loop —";
        const thinkHtml = lane.thinking
          ? `<details class="think-details"><summary>Thinking trace (${lane.thinking.length} chars)</summary><div class="think-body">${escHtml(lane.thinking)}</div></details>`
          : "";
        const written = lane.ok || lane.assistant
          ? `<div class="swarm-response-body assistant-md">${formatSwarmResponseHtml(lane.assistant)}</div>`
          : "";
        const bodyHtml = lane.ok
          ? written
          : `${written}<div class="swarm-error-banner">Lane failed: ${escHtml(lane.error || "Unknown error")}</div>`;

        return `
          <article class="swarm-card ${isPromoted ? "swarm-card-promoted" : ""}" data-lane-id="${escHtml(lane.id)}">
            <div class="swarm-card-hdr">
              <div class="swarm-card-title">
                ${isPromoted ? "★ " : ""}${escHtml(lane.label)}
              </div>
              <div class="swarm-card-badges">
                ${editorialBadges}
                ${trimmedBadge}
                ${dpoBadge}
                ${lane.cutoff ? `<span class="badge badge-danger">cutoff</span>` : ""}
              </div>
            </div>
            <div class="swarm-chips">${chipsHtml}</div>
            <div class="swarm-metrics-strip">
              <span title="KVDeck compose latency">⚡ ${Number(lane.compose_ms || 0).toFixed(2)}ms</span>
              <span title="Time to first token">TTFT ${Number(lane.ttft_ms || 0).toFixed(1)}ms</span>
              <span title="Decode throughput">${Number(lane.decode_tps || 0).toFixed(1)} tok/s</span>
              <span title="Completion tokens / floor">${Number(lane.completion_tokens || 0).toLocaleString()}t</span>
              <span class="${lane.nudge_close_think ? "swarm-metric-warn" : ""}" title="5.25 KiB loop sensor">${escHtml(loopStr)}</span>
            </div>
            ${thinkHtml}
            ${bodyHtml}
            <div class="swarm-card-footer">
              ${
                lane.ok && lane.assistant
                  ? `<button
                      class="btn btn-xs"
                      type="button"
                      data-swarm-comment="${escHtml(lane.id)}"
                      title="Save this lane's critique into sidecar margin comments without altering prose"
                    >💬 Save as Margin Comment</button>`
                  : ""
              }
              <button
                class="btn btn-xs btn-emerald"
                type="button"
                data-swarm-promote="${escHtml(lane.id)}"
                ${!lane.ok ? "disabled" : ""}
                title="Append answer to active thread &amp; apply this lane's KV view"
              >★ Promote Winner</button>
              <button
                class="btn btn-xs btn-accent"
                type="button"
                data-swarm-fork="${escHtml(lane.id)}"
                ${!lane.ok ? "disabled" : ""}
                title="Fork a new shared-VRAM thread with this winner &amp; KV view"
              >⑂ Fork Winner</button>
            </div>
          </article>
        `;
      })
      .join("");

    grid.innerHTML = `${errHtml}${cardsHtml}`;

    const handlePromote = async (laneId, forkThread) => {
      if (!swarmRun?.run_id) return;
      try {
        const res = await sdk.swarm.promote({
          runId: swarmRun.run_id,
          laneId,
          forkThread,
        });
        swarmRun.promoted_lane_id = laneId;
        sdk.ui.emitLocal("toast", {
          message: `${forkThread ? "Forked" : "Promoted"} Swarm winner (${laneId}) · active KV bus updated (Undo ready)`,
        });
        await sdk.refreshState();
        await refreshSwarmPlan({ force: true, silent: true });
        renderSwarmPanel(sdk.getState());
        return res;
      } catch (err) {
        swarmError = `Promote failed: ${err.message}`;
        renderSwarmPanel(sdk.getState());
      }
    };

    const handleSaveMarginComment = async (laneId, btnEl) => {
      const lane = (swarmRun?.lanes || []).find((l) => l.id === laneId);
      if (!lane || !lane.assistant) return;
      const curState = sdk.getState();
      const activeBricks = curState?.activeBricks || [];
      const hotBrick = activeBricks.find((b) => b.tier === "T2" && b.file);
      const laneBrickIds = new Set(Array.isArray(lane.brick_ids) ? lane.brick_ids : []);
      const laneBrick = [...activeBricks].reverse().find((b) => laneBrickIds.has(b.id) && b.file);
      const fallbackBrick = activeBricks.find((b) => b.tier !== "T0" && b.file);
      const targetPath = currentFile?.path || hotBrick?.file || laneBrick?.file || fallbackBrick?.file || "";
      if (!targetPath) {
        swarmError = "Open or mount a workspace file before saving a swarm critique as a margin comment.";
        renderSwarmPanel(curState);
        return;
      }
      let category = "continuity";
      if (lane.id === "pov_voice_coach" || lane.pov_filter) {
        category = "voice";
      } else if (
        lane.id === "blind_first_reader" ||
        (lane.view_horizon_rank !== null && lane.view_horizon_rank !== undefined)
      ) {
        category = "spoiler";
      } else if (lane.id === "continuity_story_time" || lane.sort_mode === "story_time") {
        category = "continuity";
      }
      try {
        if (btnEl) {
          btnEl.disabled = true;
          btnEl.textContent = "Saving…";
        }
        await sdk.comments.add({
          path: targetPath,
          text: String(lane.assistant || "").trim(),
          category,
          author: lane.label || lane.id,
        });
        if (btnEl) {
          btnEl.textContent = "✓ Saved to Margin";
          btnEl.classList.add("btn-emerald");
        }
        sdk.ui.emitLocal("toast", {
          message: `Saved '${lane.label || lane.id}' critique as '${category}' margin comment on ${targetPath}`,
        });
      } catch (err) {
        if (btnEl) {
          btnEl.disabled = false;
          btnEl.textContent = "💬 Save as Margin Comment";
        }
        swarmError = `Save margin comment failed: ${err.message}`;
        renderSwarmPanel(sdk.getState());
      }
    };

    grid.querySelectorAll("[data-swarm-promote]").forEach((btn) => {
      btn.addEventListener("click", () => handlePromote(btn.dataset.swarmPromote, false));
    });
    grid.querySelectorAll("[data-swarm-fork]").forEach((btn) => {
      btn.addEventListener("click", () => handlePromote(btn.dataset.swarmFork, true));
    });
    grid.querySelectorAll("[data-swarm-comment]").forEach((btn) => {
      btn.addEventListener("click", () => handleSaveMarginComment(btn.dataset.swarmComment, btn));
    });
  }

  // Right-click context menu inside editor
  function closeCtxMenu() {
    if (ctxMenuEl) {
      ctxMenuEl.remove();
      ctxMenuEl = null;
    }
  }

  textarea.addEventListener("contextmenu", (ev) => {
    if (!currentFile) return;
    ev.preventDefault();
    closeCtxMenu();
    const menu = document.createElement("div");
    menu.className = "ide-ctx-menu";
    menu.style.left = `${ev.clientX}px`;
    menu.style.top = `${ev.clientY}px`;
    menu.innerHTML = box ? `
      ${["Cut", "Copy", "Paste"].map((what) => `<button class="ide-ctx-btn" data-clip="${what.toLowerCase()}">${what}</button>`).join("")}
      <hr class="ide-ctx-line" />
      <button class="ide-ctx-btn" data-go="defined" title="F12, or Ctrl and a click">Go to where it is defined</button>
      <button class="ide-ctx-btn" data-go="used" title="Shift+F12">All places with this name</button>
      <hr class="ide-ctx-line" />
      <button class="ide-ctx-btn" data-act="excise">Hide from the model</button>
      <button class="ide-ctx-btn" data-act="hot" title="Hot T2">Load this file, nearest to the question</button>
      <button class="ide-ctx-btn" data-act="save">Save</button>
    ` : `
      <button class="ide-ctx-btn" data-act="excise">✂ Excise Selection from KV</button>
      <button class="ide-ctx-btn" data-act="hot">🔥 Mount File as Hot T2</button>
      <button class="ide-ctx-btn" data-act="save">💾 Save & Patch GPU (Ctrl+S)</button>
    `;
    menu.addEventListener("mousedown", (e) => e.preventDefault()); // the marked text stays marked
    menu.querySelectorAll("[data-clip]").forEach((b) => b.addEventListener("click", () => {
      closeCtxMenu();
      box.clip(b.dataset.clip).catch((err) => (statusLeft.textContent = `Not done: ${err.message}. The keys Ctrl+C and Ctrl+V work.`));
    }));
    menu.querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => {
      closeCtxMenu();
      box.go(b.dataset.go);
    }));
    document.body.appendChild(menu);
    ctxMenuEl = menu;
    menu.querySelector("[data-act='excise']").addEventListener("click", () => {
      closeCtxMenu();
      exciseSelection();
    });
    menu.querySelector("[data-act='hot']").addEventListener("click", async () => {
      closeCtxMenu();
      await sdk.kv.promoteHot(currentFile.path, true);
      await sdk.refreshState();
    });
    menu.querySelector("[data-act='save']").addEventListener("click", () => {
      closeCtxMenu();
      saveCurrentFile();
    });
  });

  const onDocClick = () => closeCtxMenu();
  const onDocKey = (ev) => ev.key === "Escape" && closeCtxMenu();
  document.addEventListener("click", onDocClick);
  document.addEventListener("keydown", onDocKey);

  // Editor events & Ctrl+S
  textarea.addEventListener("input", (ev) => {
    saveConflict.note(currentFile, textarea.value);
    undoHere.note(ev?.inputType);
    renderGutter();
    updateEditorHeader(sdk.getState());
  });
  textarea.addEventListener("scroll", () => {
    gutter.scrollTop = textarea.scrollTop;
  });
  textarea.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
      ev.preventDefault();
      saveCurrentFile();
    } else undoHere.key(ev);
  });
  const unsubUndo = sdk.onEvent("state_sync", (ev) => { // Undo from another place, in the chat for example
    if (String(ev?.reason).startsWith("undo:") && currentFile && !saveConflict.kept(currentFile.path)) openFile(currentFile.path);
  });

  container.querySelector("#ide-btn-save").addEventListener("click", () => saveCurrentFile());
  container.querySelector("#ide-btn-excise").addEventListener("click", () => exciseSelection());
  container.querySelector("#ide-btn-mount-hot").addEventListener("click", async () => {
    if (!currentFile) return;
    const brick = box && currentFileBrick(sdk.getState());
    if (brick) await sdk.kv.evict(brick.id);
    else await sdk.kv.promoteHot(currentFile.path, true);
    await sdk.refreshState();
  });
  wrapButton?.addEventListener("click", () => setWrap(!wrapButton.classList.contains("btn-accent")));

  container.querySelector("#preview-btn-file").addEventListener("click", () => {
    customPreviewHtml = null;
    refreshPreview();
  });
  container.querySelector("#preview-btn-demo").addEventListener("click", () => {
    const pal = PREVIEW_THEME_PALETTES[getCurrentStudioTheme()] || PREVIEW_THEME_PALETTES["sage-light"];
    const btnInk = getCurrentStudioTheme() === "sage-light" || getCurrentStudioTheme() === "manila" ? "#ffffff" : "#061826";
    customPreviewHtml = `<div style="font-family:sans-serif;padding:24px;background:${pal.bg};color:${pal.text};min-height:100vh;">
      <h2 style="color:${pal.accent};margin-top:0;">KVDeck Studio Live Sandboxed Preview</h2>
      <p>HTML, CSS, and interactive JS run inside a CSP-sandboxed iframe with zero access to <code style="background:${pal.inlineCodeBg};padding:2px 5px;border-radius:4px;">X-Studio-Human-Token</code> or remote beacons.</p>
      <button id="demo-btn" style="padding:8px 14px;border-radius:6px;border:none;background:${pal.accent};color:${btnInk};font-weight:600;cursor:pointer;">Test Interactive Counter: 0</button>
      <script>let c=0;document.getElementById('demo-btn').onclick=function(){this.textContent='Test Interactive Counter: '+(++c);};<\/script>
    </div>`;
    refreshPreview();
  });

  async function loadKvWaterfallTelemetry() {
    kvPerfLoading = true;
    try {
      kvPerfSnap = await sdk.perf.get();
    } catch (_) {
      // Leave kvPerfSnap as-is; honest unavailable message shown below
    } finally {
      kvPerfLoading = false;
      renderKvWaterfallCard();
    }
  }

  function renderKvWaterfallCard() {
    const bodyEl = container.querySelector("#kv-waterfall-body");
    const badgeEl = container.querySelector("#kv-waterfall-status-badge");
    if (!bodyEl) return;

    const fmtMsLocal = (ms) => {
      if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
      const v = Number(ms);
      if (v < 10) return `${v.toFixed(2)}ms`;
      if (v < 1000) return `${v.toFixed(1)}ms`;
      return `${(v / 1000).toFixed(2)}s`;
    };
    const fmtGbLocal = (gbs) => {
      if (gbs === null || gbs === undefined || Number.isNaN(Number(gbs)) || Number(gbs) <= 0) return "—";
      return `${Number(gbs).toFixed(2)} GB/s`;
    };
    const fmtMiBLocal = (bytes) => {
      if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes)) || Number(bytes) <= 0) return "—";
      const mib = Number(bytes) / (1024 * 1024);
      return mib >= 1024 ? `${(mib / 1024).toFixed(2)} GiB` : `${mib.toFixed(1)} MiB`;
    };
    const fmtPlacedLocal = (tps) => {
      if (!tps || Number(tps) <= 0) return "—";
      const v = Number(tps);
      if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M tok/s`;
      if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k tok/s`;
      return `${Math.round(v)} tok/s`;
    };

    if (!kvPerfSnap) {
      bodyEl.innerHTML = kvPerfLoading
        ? `<div class="muted-label">Loading bandwidth waterfall &amp; KVB3 storage contract…</div>`
        : `<div class="muted-label">Telemetry unavailable — click ↻ Refresh.</div>`;
      return;
    }

    const lk = kvPerfSnap.summary?.last_kvlink || null;
    const baselines = Array.isArray(kvPerfSnap.baselines) ? kvPerfSnap.baselines : [];
    const kvb3 = kvPerfSnap.kvb3_contract || {};

    if (badgeEl) {
      badgeEl.textContent = kvb3.kvb3_live ? "✓ KVB3 Live" : (lk ? "[live + receipt]" : "[receipt baseline]");
    }

    let liveSection = "";
    if (lk) {
      const wf = lk.waterfall || {};
      const segs = [];
      if (wf.read_ms > 0) segs.push({ cls: "wf-seg-read", label: "Read", ms: wf.read_ms });
      if (wf.verify_ms > 0) segs.push({ cls: "wf-seg-verify", label: "Verify CRC", ms: wf.verify_ms });
      if (wf.upload_ms > 0) segs.push({ cls: "wf-seg-upload", label: "PCIe Upload", ms: wf.upload_ms });
      if (wf.rope_shift_ms > 0) segs.push({ cls: "wf-seg-rope", label: "RoPE Shift", ms: wf.rope_shift_ms });
      if (wf.deltanet_ms > 0) segs.push({ cls: "wf-seg-delta", label: "DeltaNet", ms: wf.deltanet_ms });
      if (wf.overhead_ms > 0) segs.push({ cls: "wf-seg-other", label: "Compose", ms: wf.overhead_ms });
      if (wf.query_tail_ms > 0) segs.push({ cls: "wf-seg-tail", label: "Query Tail", ms: wf.query_tail_ms });
      if (!segs.length) segs.push({ cls: "wf-seg-upload", label: "Link / Compose", ms: Number(lk.compose_ms || 0) });
      const tot = Math.max(segs.reduce((a, x) => a + Number(x.ms || 0), 0), 0.001);
      liveSection = `
        <div class="wf-block">
          <div class="wf-block-hdr">
            <span><strong>Live Session Link</strong> · rev ${escHtml(lk.rev)} (${escHtml(lk.n_bricks)}b · ${escHtml(Number(lk.total_tokens || 0).toLocaleString())} tok)</span>
            <span class="badge badge-emerald">[live ${escHtml(lk.provenance || "measured")}]</span>
          </div>
          <div class="wf-bar-track">
            ${segs.map((s) => `<div class="wf-seg ${s.cls}" style="width:${Math.max(2, (s.ms / tot) * 100).toFixed(2)}%" title="${escHtml(`${s.label}: ${fmtMsLocal(s.ms)}`)}"></div>`).join("")}
          </div>
          <div class="wf-meta-row">
            <span>Context Placed: <strong>${escHtml(fmtPlacedLocal(lk.link_tok_per_sec))}</strong></span>
            <span>Bytes: <strong>${escHtml(fmtMiBLocal(lk.bytes_moved))}</strong></span>
            <span>BW: <strong>${escHtml(fmtGbLocal(lk.effective_gb_per_s))}</strong></span>
            <span>I/O: <strong>${escHtml(lk.io_mode || "—")}</strong></span>
          </div>
        </div>
      `;
    }

    let baselineSection = "";
    if (baselines.length) {
      if (!kvWaterfallBaselineId || !baselines.some((b) => b.id === kvWaterfallBaselineId)) {
        kvWaterfallBaselineId = baselines[0].id;
      }
      const act = baselines.find((b) => b.id === kvWaterfallBaselineId) || baselines[0];
      const pills = baselines
        .map((b) => {
          const shortLbl =
            b.id === "swebench_v2_ttft"
              ? "SWE-bench 12 TTFT (22.8×)"
              : b.id === "phase4_q8"
                ? "Phase 4 Q8_0 (10.03 GB/s)"
                : b.id === "phase4_f16"
                  ? "Phase 4 FP16 (13.48 GB/s)"
                  : b.id === "phase0_kvb3_io"
                    ? "KVB3 O_DIRECT (22.75 GB/s)"
                    : b.id === "exp_f3_canon_primer"
                      ? `Exp F3 Primer (${b.canon_passed}/${b.n_tasks} ${b.go ? "GO" : "NO-GO"})`
                      : b.title;
          return `<button class="wf-pill-btn ${b.id === act.id ? "active" : ""}" data-kv-wf-base="${escHtml(b.id)}">${escHtml(shortLbl)}</button>`;
        })
        .join("");

      let chartHtml = "";
      if (act.kind === "ttft_comparison") {
        const wf = act.waterfall || {};
        const baseTot = Math.max(Number(wf.baseline_ttft_ms || 1), 1);
        const bPre = (Number(wf.baseline_prefill_ms || 0) / baseTot) * 100;
        const bTail = Math.max(1.5, (Number(wf.baseline_tail_ms || 0) / baseTot) * 100);
        const kLink = Math.max(2.2, (Number(wf.compose_ms || 0) / baseTot) * 100);
        const kTail = Math.max(2.2, (Number(wf.query_tail_ms || 0) / baseTot) * 100);
        chartHtml = `
          <div class="wf-compare-rows">
            <div class="wf-compare-row">
              <div class="wf-compare-lbl"><span>Native Prefill</span><span class="wf-compare-val">${escHtml(fmtMsLocal(wf.baseline_ttft_ms))} TTFT</span></div>
              <div class="wf-bar-track">
                <div class="wf-seg wf-seg-prefill" style="width:${bPre.toFixed(2)}%" title="Prefill: ${escHtml(fmtMsLocal(wf.baseline_prefill_ms))}"></div>
                <div class="wf-seg wf-seg-tail" style="width:${bTail.toFixed(2)}%" title="Query Tail: ${escHtml(fmtMsLocal(wf.baseline_tail_ms))}"></div>
              </div>
            </div>
            <div class="wf-compare-row">
              <div class="wf-compare-lbl"><span>KVDeck Open Daemon</span><span class="wf-compare-val wf-highlight">${escHtml(fmtMsLocal(wf.ttft_ms))} TTFT · ${escHtml(act.ttft_speedup)}×</span></div>
              <div class="wf-bar-track">
                <div class="wf-seg wf-seg-upload" style="width:${kLink.toFixed(2)}%" title="Link + RoPE: ${escHtml(fmtMsLocal(wf.compose_ms))}"></div>
                <div class="wf-seg wf-seg-tail" style="width:${kTail.toFixed(2)}%" title="Query Tail: ${escHtml(fmtMsLocal(wf.query_tail_ms))}"></div>
              </div>
            </div>
          </div>
          <div class="wf-meta-row">
            <span>Placed: <strong>${escHtml(fmtPlacedLocal(act.context_placed_per_s))}</strong></span>
            <span>Parity: <strong>${escHtml(act.passed)}/${escHtml(act.n_tasks)}</strong></span>
            <span>Cutoffs: <strong>${escHtml(act.cutoffs)}</strong></span>
            <span>MaxGen: <strong>${escHtml(Number(act.max_gen || 0).toLocaleString())}</strong></span>
          </div>
        `;
      } else if (act.kind === "kvb3_io_comparison") {
        const wf = act.waterfall || {};
        const maxMs = Math.max(Number(wf.baseline_cold_ms || 1), 1);
        const slabPct = Math.max(2.5, (Number(wf.slab_warm_ms || 0) / maxMs) * 100);
        const crcReadPct = Math.max(2.0, (Number(wf.odirect_crc_read_ms || 0) / maxMs) * 100);
        const crcVerPct = Math.max(1.5, (Number(wf.odirect_crc_verify_ms || 0) / maxMs) * 100);
        const rawPct = Math.max(2.2, (Number(wf.odirect_raw_total_ms || 0) / maxMs) * 100);
        chartHtml = `
          <div class="wf-compare-rows">
            <div class="wf-compare-row">
              <div class="wf-compare-lbl"><span>KVB1 Buffered Cold (2 GiB)</span><span class="wf-compare-val">${escHtml(fmtMsLocal(wf.baseline_cold_ms))} · ${escHtml(fmtGbLocal(act.cold_baseline_gb_per_s))}</span></div>
              <div class="wf-bar-track"><div class="wf-seg wf-seg-prefill" style="width:100%" title="KVB1 Cold: ${escHtml(fmtMsLocal(wf.baseline_cold_ms))}"></div></div>
            </div>
            <div class="wf-compare-row">
              <div class="wf-compare-lbl"><span>KVB1 Reused Slab Warm</span><span class="wf-compare-val">${escHtml(fmtMsLocal(wf.slab_warm_ms))} · ${escHtml(fmtGbLocal(act.slab_warm_gb_per_s))}</span></div>
              <div class="wf-bar-track"><div class="wf-seg wf-seg-read" style="width:${slabPct.toFixed(2)}%" title="Reused Slab Warm: ${escHtml(fmtMsLocal(wf.slab_warm_ms))}"></div></div>
            </div>
            <div class="wf-compare-row">
              <div class="wf-compare-lbl"><span>KVB3 O_DIRECT + CRC32C Cold</span><span class="wf-compare-val wf-highlight">${escHtml(fmtMsLocal(wf.odirect_crc_total_ms))} · ${escHtml(fmtGbLocal(act.odirect_crc_gb_per_s))} (${escHtml(act.speedup_crc_cold)}×)</span></div>
              <div class="wf-bar-track">
                <div class="wf-seg wf-seg-upload" style="width:${crcReadPct.toFixed(2)}%" title="NVMe Read: ${escHtml(fmtMsLocal(wf.odirect_crc_read_ms))}"></div>
                <div class="wf-seg wf-seg-verify" style="width:${crcVerPct.toFixed(2)}%" title="CRC32C Verify: ${escHtml(fmtMsLocal(wf.odirect_crc_verify_ms))}"></div>
              </div>
            </div>
            <div class="wf-compare-row">
              <div class="wf-compare-lbl"><span>KVB3 O_DIRECT Parallel Cold</span><span class="wf-compare-val wf-highlight">${escHtml(fmtMsLocal(wf.odirect_raw_total_ms))} · ${escHtml(fmtGbLocal(act.odirect_raw_gb_per_s))} (${escHtml(act.speedup_odirect_cold)}×)</span></div>
              <div class="wf-bar-track"><div class="wf-seg wf-seg-tail" style="width:${rawPct.toFixed(2)}%" title="O_DIRECT Cold: ${escHtml(fmtMsLocal(wf.odirect_raw_total_ms))}"></div></div>
            </div>
          </div>
          <div class="wf-meta-row">
            <span>Size: <strong>${escHtml(fmtMiBLocal(act.bytes_moved))}</strong></span>
            <span>O_DIRECT: <strong>${escHtml(fmtGbLocal(act.odirect_raw_gb_per_s))}</strong></span>
            <span>+CRC32C: <strong>${escHtml(fmtGbLocal(act.odirect_crc_gb_per_s))}</strong></span>
            <span>Speedup: <strong>${escHtml(act.speedup_odirect_cold)}×</strong></span>
          </div>
        `;
      } else if (act.kind === "exp_f3_gate") {
        const arms = Array.isArray(act.arms) ? act.arms : [];
        const armRows = arms
          .map((a) => {
            const pct = Math.max(a.passed > 0 ? 6 : 2, Number(a.pass_rate_pct || 0));
            const segCls =
              a.id === "arm2_canon_stripped_postmap"
                ? "wf-seg-tail"
                : a.id === "arm1_native_stripped"
                  ? "wf-seg-upload"
                  : a.id === "arm4_neg_wrong_lib"
                    ? "wf-seg-prefill"
                    : "wf-seg-read";
            const hi = a.id === "arm2_canon_stripped_postmap" || a.id === "arm1_native_stripped";
            return `
              <div class="wf-compare-row">
                <div class="wf-compare-lbl">
                  <span>${escHtml(a.label)}</span>
                  <span class="wf-compare-val ${hi ? "wf-highlight" : ""}">${escHtml(a.passed)}/${escHtml(a.n)} (${escHtml(a.pass_rate_pct)}%) · ${escHtml(Math.round(a.mean_gen || 0).toLocaleString())}t · ${escHtml(a.cutoffs)} cut · KL ${escHtml(a.mean_kl)}</span>
                </div>
                <div class="wf-bar-track">
                  <div class="wf-seg ${segCls}" style="width:${pct.toFixed(1)}%" title="${escHtml(`${a.label}: ${a.passed}/${a.n} Pass@1, MeanGen=${a.mean_gen}, KL=${a.mean_kl}`)}"></div>
                </div>
              </div>
            `;
          })
          .join("");
        chartHtml = `
          <div class="wf-compare-rows">${armRows}</div>
          <div class="wf-meta-row">
            <span>Verdict: <strong>${escHtml(act.verdict)}</strong></span>
            <span>Canon+Stripped: <strong>${escHtml(act.canon_passed)}/${escHtml(act.n_tasks)}</strong></span>
            <span>MeanGen Δ: <strong>${Number(act.meangen_delta_pct || 0).toFixed(1)}%</strong></span>
            <span>Wrong-Lib: <strong>${escHtml(act.wrong_lib_passed)}/${escHtml(act.n_tasks)}</strong></span>
          </div>
        `;
      } else {
        const wf = act.waterfall || {};
        const segs = [
          { cls: "wf-seg-upload", label: "PCIe Upload", ms: wf.upload_ms || 0 },
          { cls: "wf-seg-rope", label: "RoPE Shift", ms: wf.rope_shift_ms || 0 },
          { cls: "wf-seg-delta", label: "DeltaNet", ms: wf.deltanet_ms || 0 },
          { cls: "wf-seg-other", label: "Sync", ms: wf.overhead_ms || 0 },
        ].filter((x) => x.ms > 0);
        const tot = Math.max(segs.reduce((a, x) => a + x.ms, 0), 0.001);
        chartHtml = `
          <div class="wf-compare-lbl" style="margin-bottom:4px;">
            <span>Warm RAM→VRAM (${escHtml(act.io_mode)})</span>
            <span class="wf-compare-val wf-highlight">${escHtml(fmtMsLocal(wf.compose_ms))} · ${escHtml(act.speedup_vs_prefill)}× vs ${escHtml(fmtMsLocal(act.gold_prefix_ms))} prefill</span>
          </div>
          <div class="wf-bar-track">
            ${segs.map((s) => `<div class="wf-seg ${s.cls}" style="width:${Math.max(2, (s.ms / tot) * 100).toFixed(2)}%" title="${escHtml(`${s.label}: ${fmtMsLocal(s.ms)}`)}"></div>`).join("")}
          </div>
          <div class="wf-legend">
            ${segs.map((s) => `<span class="wf-leg-item"><span class="wf-swatch ${s.cls}"></span>${escHtml(s.label)} ${escHtml(fmtMsLocal(s.ms))}</span>`).join("")}
          </div>
          <div class="wf-meta-row">
            <span>Bytes: <strong>${escHtml(fmtMiBLocal(act.bytes_moved))}</strong></span>
            <span>PCIe BW: <strong>${escHtml(fmtGbLocal(act.upload_gb_per_s))}</strong></span>
            <span>Cold NVMe: <strong>${escHtml(fmtMsLocal(wf.read_ms))}</strong> (${escHtml(fmtGbLocal(act.nvme_read_gb_per_s))})</span>
            <span>Placed: <strong>${escHtml(fmtPlacedLocal(act.context_placed_per_s))}</strong></span>
          </div>
        `;
      }

      baselineSection = `
        <div class="wf-block">
          <div class="wf-block-hdr">
            <span><strong>Committed Receipt Baseline</strong> · ${escHtml(act.subtitle)}</span>
            <span class="badge">[receipt baseline]</span>
          </div>
          <div class="wf-pill-row">${pills}</div>
          ${chartHtml}
          <div class="wf-receipt-row">
            <span class="muted-label">I/O: <code>${escHtml(act.io_mode || "—")}</code> · Format: <code>${escHtml(act.brick_format || "—")}</code></span>
            ${
              String(act.receipt_path || "").startsWith("ext://")
                ? `<span class="muted-label" title="Loaded from extra local receipts directory">📄 ${escHtml(act.receipt_path)}</span>`
                : `<button class="wf-receipt-link" data-kv-open-receipt="${escHtml(act.receipt_path)}" title="Open receipt JSON in Code Editor">📄 ${escHtml(act.receipt_path)}</button>`
            }
          </div>
        </div>
      `;
    } else {
      baselineSection = `<div class="muted-label" style="font-size:11px;">No committed receipt baselines found in <code>experiments/results/</code>.</div>`;
    }

    const crcTxt = kvb3.crc_verified === true ? "✓ CRC32C OK" : kvb3.crc_verified === false ? "✗ CRC Mismatch" : "⏳ Phase 1";
    const idTxt = kvb3.identity_verified === true ? "✓ Identity Verified" : kvb3.identity_verified === false ? "✗ Identity Mismatch" : "⏳ arch/primer/params (Phase 1)";

    bodyEl.innerHTML = `
      ${liveSection}
      ${baselineSection}
      <div class="kvb3-contract-grid">
        <div class="vram-stat">
          <div class="vram-stat-label">Active I/O Path</div>
          <div class="vram-stat-val">${escHtml(kvb3.active_io_mode || "— (idle)")}</div>
        </div>
        <div class="vram-stat">
          <div class="vram-stat-label">Brick Container</div>
          <div class="vram-stat-val">${escHtml(kvb3.active_format || "Phase 1 ready")}</div>
        </div>
        <div class="vram-stat">
          <div class="vram-stat-label">3-Way SSD Policy</div>
          <div class="vram-stat-val" title="Auto Active Spill: OFF (Optane-ready) · Manual Read-Only Libs: Gen5 RAID0 (0 B/read) · Index: External SQLite">${kvb3.ssd_spill_enabled ? "Optane Spill ON" : "OFF · RO OK"}</div>
        </div>
        <div class="vram-stat">
          <div class="vram-stat-label">KVB3 Integrity</div>
          <div class="vram-stat-val" title="model_arch_id · primer_hash · params_hash · crc32c">${escHtml(crcTxt)}</div>
        </div>
      </div>
      <div class="muted-label" style="font-size:10.5px;margin-top:4px;">
        KVB3 Contract: <code>${escHtml(idTxt)}</code> · Shipped I/O: <code>vram-cow</code> · <code>pcie-pinned</code> · <code>pread-odirect</code> (<code>io_uring</code> · <code>cufile-*</code> gated)
      </div>
    `;

    bodyEl.querySelectorAll("[data-kv-wf-base]").forEach((btn) => {
      btn.addEventListener("click", () => {
        kvWaterfallBaselineId = btn.dataset.kvWfBase;
        renderKvWaterfallCard();
      });
    });

    bodyEl.querySelectorAll("[data-kv-open-receipt]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const rp = btn.dataset.kvOpenReceipt;
        if (!rp) return;
        sdk.ui.openTab("editor");
        await openFile(rp);
      });
    });
  }

  async function loadPinnedLibraries() {
    pinnedLibsLoading = true;
    pinnedLibsError = null;
    try {
      pinnedLibsState = await sdk.kv.pinnedLibraries.list();
    } catch (err) {
      pinnedLibsError = err?.message || "Failed to load pinned libraries";
    } finally {
      pinnedLibsLoading = false;
      renderPinnedLibrariesCard();
    }
  }

  function renderPinnedLibrariesCard() {
    const host = container.querySelector("#kv-pinned-libs-body");
    const badge = container.querySelector("#kv-pinned-libs-badge");
    if (!host) return;
    if (pinnedLibsError) {
      host.innerHTML = `<div class="muted-label" style="color:var(--danger);">${escHtml(pinnedLibsError)}</div>`;
      return;
    }
    if (!pinnedLibsState) {
      host.innerHTML = pinnedLibsLoading
        ? `<div class="muted-label">Loading pinned read-only libraries…</div>`
        : `<div class="muted-label">No pinned read-only packs yet.</div>`;
      return;
    }
    const libs = Array.isArray(pinnedLibsState.libraries) ? pinnedLibsState.libraries : [];
    const layout = pinnedLibsState.bus_layout || null;
    if (badge) {
      badge.textContent = libs.length
        ? `${libs.length} Pinned · ${pinnedLibsState.total_est_kvb3_mib ?? 0} MiB est · 0 B/read`
        : "Auto Spill OFF · Manual Ready";
    }

    const prefixStripHtml = (() => {
      const roCount = layout?.shared_prefix_immutable?.length || 0;
      const wsCount = layout?.mutable_workspace?.length || 0;
      const hotCount = layout?.mutable_hot?.length || 0;
      const primersStr = (layout?.canonical_primers || []).join(", ") || "B0_canon";
      const f3 = pinnedLibsState.exp_f3_gate || null;
      const f3Verified = Boolean(f3 && f3.go === true);
      const prefixTitle = f3Verified
        ? `Exp F3 VERIFIED GO (${f3.canon_passed}/${f3.n_tasks} vs ${f3.control_passed}/${f3.n_tasks} control, ${f3.wrong_lib_passed}/${f3.n_tasks} wrong-lib, MeanGen ${Number(f3.meangen_delta_pct || 0).toFixed(1)}%, 0 cutoffs, 0 DeltaNet snapshot slots)`
        : "Planned V7 Shared-Prefix Bus Order preview: immutable libraries precede mutable __repo_map__ once Exp F3 receipt is present";
      const prefixLbl = f3Verified
        ? `🔒 V7 Shared Prefix · Exp F3 GO (${escHtml(f3.canon_passed)}/${escHtml(f3.n_tasks)} vs ${escHtml(f3.wrong_lib_passed)}/${escHtml(f3.n_tasks)} wrong-lib):`
        : "🔒 Planned V7 Preview — Shared Prefix:";
      return `
        <div class="v7-prefix-strip" title="${escHtml(prefixTitle)}">
          <span class="v7-zone v7-zone-shared">${prefixLbl} <strong>${escHtml(primersStr)}</strong> | ${escHtml(roCount)} RO Lib</span>
          <span class="v7-arrow">→</span>
          <span class="v7-zone v7-zone-mutable">✎ Mutable Suffix: <strong>T0_repo_map</strong> | ${escHtml(wsCount)} WS | ${escHtml(hotCount)} Hot</span>
        </div>
      `;
    })();

    if (!libs.length) {
      host.innerHTML = `${prefixStripHtml}<div class="muted-label" style="font-size:11px;padding:4px 0;">No static library packs pinned yet. Choose a Canonical Primer + comma-separated workspace files or folders above to create a write-once read-only KVB3 library manifest (0 B SSD wear per read).</div>`;
      return;
    }
    host.innerHTML = `${prefixStripHtml}<div class="pinned-lib-list">${libs
      .map((lib) => {
        const driftBadge =
          lib.drift_status === "sealed_readonly"
            ? `<span class="badge badge-emerald" title="Content SHA ${escHtml(lib.source_sha256)} unchanged on disk">✓ sealed</span>`
            : lib.drift_status === "stale_source_changed"
              ? `<span class="badge badge-warn" title="Source files changed since pinning">⚠ source changed</span>`
              : `<span class="badge badge-warn">⚠ source missing</span>`;
        const isStrippedActive = Boolean(lib.kvb3_verified || lib.last_mount_mode === "kvb3_odirect_stripped");
        const modeBadge = isStrippedActive
          ? `<span class="badge badge-emerald" title="Verified KVB3 Stripped artifact (0 DeltaNet snapshot slots)">STRIPPED · 0 slots</span>`
          : `<span class="badge" title="Manifest pinned; mounts via T1 source fallback until a verified .kvb3 artifact + Helios P0-3 is active">manifest · T1 source</span>`;
        const kvbBadge = lib.kvb3_verified
          ? `<span class="badge badge-emerald" title="CRC32C verified on disk${lib.kvb3_idx_k_contiguous ? " · IDX_K-first contiguous" : ""}">✓ KVB3 Disk</span>`
          : "";
        const filePreview = (lib.files || []).slice(0, 3).join(", ") + ((lib.files || []).length > 3 ? ` +${lib.files.length - 3}` : "");
        const pHashShort = String(lib.primer_hash_hex || "").slice(0, 8);
        const kvbTelem = lib.last_kvb3_telemetry && typeof lib.last_kvb3_telemetry === "object" ? lib.last_kvb3_telemetry : null;
        const kvbTelemHtml = kvbTelem && lib.last_mount_mode === "kvb3_odirect_stripped"
          ? `<span>Helios P0-3: <strong>${escHtml(kvbTelem.read_ms ?? kvbTelem.elapsed_ms ?? "—")} ms</strong>${kvbTelem.ram_bytes ? ` · ${(Number(kvbTelem.ram_bytes) / (1024 * 1024)).toFixed(1)} MiB` : ""}${kvbTelem.idx_k_layers ? ` · ${escHtml(kvbTelem.idx_k_layers)}L IDX_K` : ""}</span>`
          : "";
        return `
          <div class="pinned-lib-row">
            <div class="pinned-lib-top">
              <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;min-width:0;">
                <strong>${escHtml(lib.name)}</strong>
                <span class="badge">${escHtml(lib.primer_id || "canon:code_py:v1")}${pHashShort ? ` · ${escHtml(pHashShort)}` : ""}</span>
                ${modeBadge}
                ${kvbBadge}
                ${driftBadge}
              </div>
              <div style="display:flex;gap:4px;flex-shrink:0;">
                <button class="btn btn-xs btn-accent" data-pinlib-mount="${escHtml(lib.id)}" title="Mount pack files onto active KV bus (Stripped KVB3 when available, else T1 fallback · 0 B SSD wear)">⚡ Mount RO</button>
                <button class="btn btn-xs btn-danger" data-pinlib-del="${escHtml(lib.id)}" title="Unpin library pack from manifest">✕ Unpin</button>
              </div>
            </div>
            <div class="pinned-lib-meta">
              <span>${escHtml(lib.file_count)} file(s) · ~${escHtml(Number(lib.est_tokens || 0).toLocaleString())} tok</span>
              <span>Est KVB3: <strong>${escHtml(lib.est_kvb3_mib)} MiB</strong> (${escHtml(lib.tbw_pct_of_24h_cap)}% of 24h cap)</span>
              <span>Reads: <strong>${escHtml(lib.read_hits || 0)}</strong> (0 B wear)</span>
              ${kvbTelemHtml}
            </div>
            <div class="muted-label" style="font-size:10.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escHtml((lib.files || []).join(", "))}">${escHtml(filePreview)}</div>
          </div>
        `;
      })
      .join("")}</div>`;

    host.querySelectorAll("[data-pinlib-mount]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = btn.dataset.pinlibMount;
        if (!pid) return;
        try {
          await sdk.kv.pinnedLibraries.mount(pid);
          await Promise.all([sdk.refreshState(), loadPinnedLibraries()]);
        } catch (err) {
          pinnedLibsError = err?.message || "Mount failed";
          renderPinnedLibrariesCard();
        }
      });
    });

    host.querySelectorAll("[data-pinlib-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = btn.dataset.pinlibDel;
        if (!pid) return;
        try {
          await sdk.kv.pinnedLibraries.remove(pid);
          await loadPinnedLibraries();
        } catch (err) {
          pinnedLibsError = err?.message || "Unpin failed";
          renderPinnedLibrariesCard();
        }
      });
    });
  }

  container.querySelector("#pinned-lib-fill-btn")?.addEventListener("click", () => {
    const nameEl = container.querySelector("#pinned-lib-name");
    const pathsEl = container.querySelector("#pinned-lib-paths");
    const st = sdk.getState();
    const t1Files = (st?.activeBricks || []).filter((b) => b.file && b.tier === "T1").map((b) => b.file);
    const chosen = t1Files.length ? t1Files : (currentFile?.path ? [currentFile.path] : ["docs/ARCHITECTURE.md", "kvlink/kvb_format.py"]);
    if (pathsEl) pathsEl.value = chosen.join(", ");
    if (nameEl && !nameEl.value.trim()) {
      nameEl.value = t1Files.length ? `Mounted T1 Reference (${t1Files.length}f)` : (currentFile?.path ? `Ref: ${currentFile.path.split("/").pop()}` : "KVDeck Core Reference");
    }
  });

  container.querySelector("#pinned-lib-add-btn")?.addEventListener("click", async () => {
    const nameEl = container.querySelector("#pinned-lib-name");
    const pathsEl = container.querySelector("#pinned-lib-paths");
    const primerEl = container.querySelector("#pinned-lib-primer");
    const kvb3El = container.querySelector("#pinned-lib-kvb3-path");
    const name = (nameEl?.value || "").trim();
    const rawPaths = (pathsEl?.value || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const primerId = (primerEl?.value || "auto").trim();
    const kvb3Path = (kvb3El?.value || "").trim() || null;
    if (!name || !rawPaths.length) {
      pinnedLibsError = "Enter a pack name and at least one workspace file or folder path.";
      renderPinnedLibrariesCard();
      return;
    }
    try {
      pinnedLibsError = null;
      await sdk.kv.pinnedLibraries.pin({
        name,
        paths: rawPaths,
        kvType: "q8_0",
        primerId,
        kvb3Path,
        confirmOneTimeWrite: true,
      });
      if (nameEl) nameEl.value = "";
      if (pathsEl) pathsEl.value = "";
      if (kvb3El) kvb3El.value = "";
      await loadPinnedLibraries();
    } catch (err) {
      pinnedLibsError = err?.message || "Failed to pin read-only library";
      renderPinnedLibrariesCard();
    }
  });

  async function loadHeadroomStaged() {
    headroomError = null;
    try {
      headroomState = await sdk.mem.staged();
    } catch (err) {
      headroomError = err?.message || "Failed to load RAM headroom queue";
    } finally {
      renderHeadroomDrawer(sdk.getState());
    }
  }

  async function runMemSearch(rawQuery = null, rawScope = null) {
    const inp = container.querySelector("#mem-search-input");
    const sel = container.querySelector("#mem-search-scope");
    if (rawQuery !== null && inp) inp.value = String(rawQuery);
    if (rawScope !== null && sel) sel.value = String(rawScope);
    memSearchQuery = String(inp?.value || "").trim();
    memSearchScope = String(sel?.value || "all");
    if (!memSearchQuery) {
      memSearchResult = null;
      memSearchError = null;
      renderMemSearchCard();
      return;
    }
    memSearchLoading = true;
    memSearchError = null;
    renderMemSearchCard();
    try {
      memSearchResult = await sdk.mem.search({
        query: memSearchQuery,
        scope: memSearchScope,
        hops: 1,
        topK: 10,
      });
    } catch (err) {
      memSearchError = err?.message || "Hybrid mem.search failed";
      memSearchResult = null;
    } finally {
      memSearchLoading = false;
      renderMemSearchCard();
    }
  }

  function renderMemSearchCard() {
    const host = container.querySelector("#kv-mem-search-body");
    const badge = container.querySelector("#kv-mem-search-badge");
    if (!host) return;
    if (memSearchLoading) {
      if (badge) badge.textContent = "Searching…";
      host.innerHTML = `<div class="muted-label" style="font-size:11px;">Running Exact + 5-arg FTS5 BM25 + 1-hop PPR over guardrailed index…</div>`;
      return;
    }
    if (memSearchError) {
      if (badge) badge.textContent = "Error";
      host.innerHTML = `<div class="muted-label" style="color:var(--danger);font-size:11px;">${escHtml(memSearchError)}</div>`;
      return;
    }
    if (!memSearchResult) {
      if (badge) badge.textContent = "Ready · Guardrailed";
      host.innerHTML = `<div class="muted-label" style="font-size:11px;">Run a query (or press <code>⌘K</code> → <code>mem:&lt;query&gt;</code>) to rank exact symbols, 5-arg FTS5 BM25 hits, and 1-hop graph bridge files. Stage candidates into RAM Headroom with <strong>0 active GPU attention tokens</strong>.</div>`;
      return;
    }
    const hits = Array.isArray(memSearchResult.hits) ? memSearchResult.hits : [];
    const stagedSet = new Set((headroomState?.items || []).map((i) => i.path));
    const mountedSet = new Set((sdk.getState()?.activeBricks || []).map((b) => b.file).filter(Boolean));
    if (badge) {
      badge.textContent = `${hits.length} hit(s) · ${memSearchResult.elapsed_ms ?? 0} ms · ${memSearchResult.total_candidates ?? 0} indexed`;
    }
    if (!hits.length) {
      host.innerHTML = `<div class="muted-label" style="font-size:11px;">No guardrailed matches for <code>${escHtml(memSearchResult.query || "")}</code> in scope <code>${escHtml(memSearchResult.scope || "all")}</code>.</div>`;
      return;
    }
    host.innerHTML = `<div class="mem-hit-list">${hits
      .map((h) => {
        const parts = h.rrf_breakdown || {};
        const isPurePpr = Boolean(parts.ppr_graph && !parts.exact && !parts.fts5);
        const chanPills = [
          parts.exact ? `<span class="mem-chan-pill">Exact</span>` : "",
          parts.fts5 ? `<span class="mem-chan-pill">FTS5</span>` : "",
          parts.ppr_graph ? `<span class="mem-chan-pill ${isPurePpr ? "ppr-bridge" : ""}">${isPurePpr ? "1-hop PPR bridge" : "1-hop PPR"}</span>` : "",
        ].join("");
        const isStaged = headroomState ? stagedSet.has(h.path) : Boolean(h.already_staged);
        const isMounted = mountedSet.has(h.path);
        const syms = (h.matched_symbols || []).slice(0, 3).join(", ");
        const scopeTag = h.scope === "libraries" ? `<span class="badge badge-emerald">RO Lib</span>` : `<span class="badge">ws</span>`;
        return `
          <div class="mem-hit-row">
            <div class="mem-hit-top">
              <div class="mem-hit-left">
                <strong>${escHtml(h.path)}</strong>
                <span class="badge">L${escHtml(h.line_start)}–${escHtml(h.line_end)}</span>
                ${scopeTag}
                ${chanPills}
              </div>
              <div class="mem-hit-actions">
                <button class="btn btn-xs" data-mem-stage="${escHtml(h.path)}" data-mem-score="${escHtml(h.score)}" data-mem-scope="${escHtml(h.scope || "workspace")}" data-mem-syms="${escHtml(syms)}" ${isStaged ? "disabled" : ""} title="Stage into calm RAM Headroom (0 active GPU attention tokens)">${isStaged ? "✓ In RAM" : "📥 Stage RAM (0 Attn)"}</button>
                <button class="btn btn-xs btn-accent" data-mem-mount="${escHtml(h.path)}" ${isMounted ? "disabled" : ""} title="Mount directly onto active KV bus (T1)">${isMounted ? "✓ Mounted" : "⚡ Mount T1"}</button>
                <button class="btn btn-xs" data-mem-jump="${escHtml(h.path)}" data-mem-l0="${escHtml(h.line_start)}" data-mem-l1="${escHtml(h.line_end)}" title="Open in Code Editor">Jump</button>
              </div>
            </div>
            <div class="mem-hit-meta">
              <span>RRF: <strong>${Number(h.score || 0).toFixed(4)}</strong></span>
              <span>~${Number(h.est_tokens || 0).toLocaleString()} tok</span>
              <span>Est KV RAM: <strong>${escHtml(h.est_kv_ram_mib ?? "—")} MiB</strong></span>
              ${syms ? `<span>Symbols: <code>${escHtml(syms)}</code></span>` : ""}
            </div>
            <div class="mem-hit-snippet" title="${escHtml(h.snippet || "")}">${escHtml(h.snippet || "")}</div>
          </div>
        `;
      })
      .join("")}</div>`;

    host.querySelectorAll("[data-mem-stage]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.memStage;
        if (!p) return;
        try {
          const syms = (btn.dataset.memSyms || "").split(",").map((s) => s.trim()).filter(Boolean);
          const res = await sdk.mem.stage({
            path: p,
            reason: `mem.search("${memSearchQuery}")`,
            score: btn.dataset.memScore ? Number(btn.dataset.memScore) : null,
            symbols: syms,
            scope: btn.dataset.memScope || "workspace",
          });
          if (res?.headroom) headroomState = res.headroom;
          await sdk.refreshState();
          renderMemSearchCard();
          renderHeadroomDrawer(sdk.getState());
          sdk.ui.emitLocal("toast", { message: `Staged ${p} in RAM Headroom (0 active GPU attention tokens)` });
        } catch (err) {
          memSearchError = err?.message || "Failed to stage candidate";
          renderMemSearchCard();
        }
      });
    });

    host.querySelectorAll("[data-mem-mount]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.memMount;
        if (!p) return;
        try {
          await sdk.kv.mountFile(p, "T1");
          await sdk.refreshState();
          renderMemSearchCard();
        } catch (err) {
          memSearchError = err?.message || "Mount failed";
          renderMemSearchCard();
        }
      });
    });

    host.querySelectorAll("[data-mem-jump]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.memJump;
        const l0 = Number(btn.dataset.memL0 || 1);
        const l1 = Number(btn.dataset.memL1 || l0);
        if (!p) return;
        sdk.ui.openTab("editor");
        await openFile(p);
        showLines({ startLine: l0, endLine: l1, label: `mem.search hit` });
      });
    });
  }

  function renderHeadroomDrawer(st) {
    const host = container.querySelector("#kv-headroom-body");
    const badge = container.querySelector("#kv-headroom-badge");
    if (!host) return;
    if (st?.headroomStaged) {
      headroomState = st.headroomStaged;
    }
    const hr = headroomState || {
      items: [],
      count: 0,
      total_est_tokens: 0,
      total_est_kv_ram_mib: 0,
      attention_tokens_cost: 0,
      mem_available_gib: null,
      headroom_floor_gib: null,
      headroom_ok: true,
    };
    const items = Array.isArray(hr.items) ? hr.items : [];
    const floorTxt = hr.headroom_floor_gib != null ? `≥ ${hr.headroom_floor_gib} GiB` : "not reported";
    const memTxt = hr.mem_available_gib !== null && hr.mem_available_gib !== undefined
      ? `Host MemAvailable: ${hr.mem_available_gib} GiB (floor ${floorTxt})`
      : `Host RAM Floor: ${floorTxt}`;
    if (badge) {
      badge.textContent = items.length
        ? `${items.length} Staged · 0 Active GPU Tokens · Does Not Distract <think>`
        : "0 Active GPU Tokens · Does Not Distract <think>";
    }
    const errHtml = headroomError ? `<div class="muted-label" style="color:var(--danger);font-size:11px;margin-bottom:5px;">${escHtml(headroomError)}</div>` : "";
    const bannerHtml = `
      <div class="headroom-banner">
        <span>Speculative candidates stay in calm host DDR5 headroom (<strong>0 GPU attention cost</strong>) until promoted.</span>
        <span><strong>${escHtml(memTxt)}</strong> · Est Queue: <strong>${escHtml(hr.total_est_kv_ram_mib ?? 0)} MiB</strong></span>
      </div>
    `;
    if (!items.length) {
      host.innerHTML = `${errHtml}${bannerHtml}<div class="muted-label" style="font-size:11px;">Queue empty. Click <code>📥 Stage RAM (0 Attn)</code> on any <code>mem.search</code> hit above to stage it without cluttering the active KV bus.</div>`;
      return;
    }
    host.innerHTML = `${errHtml}${bannerHtml}<div class="headroom-list">${items
      .map((item) => {
        const syms = (item.matched_symbols || []).slice(0, 3).join(", ");
        return `
          <div class="headroom-row">
            <div class="headroom-top">
              <div class="headroom-left">
                <strong>${escHtml(item.path)}</strong>
                <span class="badge badge-emerald">0 Attn Tokens</span>
                ${item.already_mounted ? `<span class="badge badge-T1">on bus</span>` : ""}
              </div>
              <div class="headroom-actions">
                <button class="btn btn-xs btn-accent" data-hr-promote="${escHtml(item.path)}" title="Promote from RAM Headroom onto active KV bus (T1 · Undoable)">⚡ Promote to Bus</button>
                <button class="btn btn-xs btn-danger" data-hr-dismiss="${escHtml(item.path)}" title="Dismiss from RAM Headroom queue">✕ Dismiss</button>
              </div>
            </div>
            <div class="headroom-meta">
              <span>~${Number(item.est_tokens || 0).toLocaleString()} tok</span>
              <span>Est KV RAM: <strong>${escHtml(item.est_kv_ram_mib ?? 0)} MiB</strong></span>
              <span>${escHtml(item.reason || "Staged")}</span>
              ${syms ? `<span>Symbols: <code>${escHtml(syms)}</code></span>` : ""}
            </div>
          </div>
        `;
      })
      .join("")}</div>`;

    host.querySelectorAll("[data-hr-promote]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.hrPromote;
        if (!p) return;
        try {
          headroomError = null;
          const res = await sdk.mem.promote({ path: p, tier: "T1" });
          if (res?.headroom) headroomState = res.headroom;
          await sdk.refreshState();
          renderHeadroomDrawer(sdk.getState());
          renderMemSearchCard();
          sdk.ui.emitLocal("toast", { message: `Promoted ${p} from RAM Headroom → active T1 KV bus (Undo ready)` });
        } catch (err) {
          headroomError = err?.message || "Promote failed";
          renderHeadroomDrawer(sdk.getState());
        }
      });
    });

    host.querySelectorAll("[data-hr-dismiss]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const p = btn.dataset.hrDismiss;
        if (!p) return;
        try {
          headroomError = null;
          const res = await sdk.mem.dismiss(p);
          if (res?.headroom) headroomState = res.headroom;
          await sdk.refreshState();
          renderHeadroomDrawer(sdk.getState());
          renderMemSearchCard();
        } catch (err) {
          headroomError = err?.message || "Dismiss failed";
          renderHeadroomDrawer(sdk.getState());
        }
      });
    });
  }

  container.querySelector("#mem-search-run-btn")?.addEventListener("click", () => runMemSearch());
  container.querySelector("#mem-search-input")?.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      runMemSearch();
    }
  });
  container.querySelector("#mem-search-scope")?.addEventListener("change", () => {
    if ((container.querySelector("#mem-search-input")?.value || "").trim()) {
      runMemSearch();
    }
  });

  container.querySelector("#kv-btn-refresh-vram").addEventListener("click", async () => {
    await sdk.refreshState();
    await Promise.all([loadKvWaterfallTelemetry(), loadPinnedLibraries(), loadHeadroomStaged(), sigkvCtrl?.refresh()]);
  });

  container.querySelectorAll(".kql-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => runKqlQuery(btn.dataset.kql));
  });
  container.querySelector("#kql-run-btn")?.addEventListener("click", () => {
    const q = container.querySelector("#kql-input")?.value || "";
    runKqlQuery(q);
  });
  container.querySelector("#kql-input")?.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      runKqlQuery(ev.target.value);
    }
  });

  container.querySelector("#swarm-preset-select")?.addEventListener("change", (ev) => {
    swarmPreset = ev.target.value || "full_plus_trim";
    swarmRun = null;
    swarmError = null;
    refreshSwarmPlan({ force: true, silent: false });
  });
  container.querySelector("#swarm-btn-refresh")?.addEventListener("click", () => {
    swarmRun = null;
    swarmError = null;
    refreshSwarmPlan({ force: true, silent: false });
  });
  container.querySelector("#swarm-btn-run")?.addEventListener("click", () => {
    runParallelSwarm();
  });
  container.querySelector("#swarm-prompt-input")?.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      runParallelSwarm();
    }
  });

  // Register real WebMCP UI-piloting tools (within declared ["ui", "kv"] namespaces)
  sdk.webmcp.registerTool(
    {
      name: "ui.open_file",
      description: "Open a workspace file in the IDE editor and optionally mount it as Hot T2.",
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
        sdk.ui.openTab("editor");
        return openFile(String(path), { mountHot: Boolean(mount_hot) });
      },
    },
    "code_ide"
  );

  sdk.webmcp.registerTool(
    {
      name: "ui.highlight_lines",
      description: "Highlight a specific line range in the active code editor.",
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
        if (path && (!currentFile || currentFile.path !== path)) {
          await openFile(String(path));
        }
        sdk.ui.openTab("editor");
        showLines({
          startLine: Math.max(1, Number(start_line)),
          endLine: Math.max(Number(start_line), Number(end_line)),
          label: label || "Highlighted by Agent",
        });
        statusLeft.textContent = `Highlighted lines ${highlightRange.startLine}–${highlightRange.endLine}`;
        return { ok: true, start_line: highlightRange.startLine, end_line: highlightRange.endLine };
      },
    },
    "code_ide"
  );

  sdk.webmcp.registerTool(
    {
      name: "ui.set_preview",
      description: "Render HTML or Markdown inside the sandboxed Live Preview tab.",
      inputSchema: {
        type: "object",
        properties: {
          html: { type: "string" },
          title: { type: "string" },
        },
        required: ["html"],
      },
      risk: "read_ui",
      async handler({ html, title }) {
        customPreviewHtml = String(html || "");
        sdk.ui.openTab("preview");
        refreshPreview();
        if (title) container.querySelector("#preview-title").textContent = String(title);
        return { ok: true, rendered_chars: customPreviewHtml.length };
      },
    },
    "code_ide"
  );

  sdk.webmcp.registerTool(
    {
      name: "kv.highlight_pages",
      description: "Open the KV Inspector tab and highlight specific 64-token GPU pages for a brick.",
      inputSchema: {
        type: "object",
        properties: {
          brick_id: { type: "string" },
          page_indices: { type: "array", items: { type: "integer" } },
        },
        required: ["brick_id"],
      },
      risk: "kv",
      async handler({ brick_id, page_indices }) {
        const st = sdk.getState();
        const info = st?.brickPageMap?.[brick_id];
        const indices = Array.isArray(page_indices) && page_indices.length
          ? page_indices.map(Number)
          : (info?.page_spans || []).map((s) => s.page_index);
        highlightedPages = new Set(indices);
        sdk.ui.openTab("kv_inspector");
        renderKVInspector(st);
        return { ok: true, brick_id, highlighted: indices };
      },
    },
    "code_ide"
  );

  const unsubTab = sdk.ui.onLocal("tab_changed", ({ tabId }) => switchPanel(tabId));
  const unsubTheme = sdk.ui.onLocal("theme_changed", () => {
    if (activeTab === "preview") refreshPreview();
  });
  const unsubOpen = sdk.ui.onLocal("open_file", async ({ path, stay = false, line, column, length }) => {
    sdk.ui.openTab("editor");
    const here = path === currentFile?.path && Boolean(line);
    if (here) sdk.ui.emitLocal("file_shown", { path }); // its tab comes to the front, also from the preview
    const { ok } = here ? { ok: true } : await openFile(path);
    if (ok && box && line) box.select({ line, column, length });
    if (ok && box && !stay) textarea.focus();
  });
  // Version 2 has tabs: a file can be closed, saved from outside, and shown anew when somebody else has written it.
  const unsubTabs = [
    sdk.ui.onLocal("close_file", ({ path = currentFile?.path }) => {
      if (path) saveConflict.drop(path);
      if (!currentFile || currentFile.path !== path) return;
      currentFile = null;
      textarea.value = "";
      box?.opened("");
      box?.setHidden([]);
      saveConflict.close();
      undoHere.show();
      statusLeft.textContent = "";
      updateEditorHeader(sdk.getState());
      renderGutter();
    }),
    sdk.ui.onLocal("save_file", async ({ path, done }) => {
      if (currentFile?.path !== path) await openFile(path);
      await saveCurrentFile();
      done(!saveConflict.paths().includes(path));
    }),
    sdk.ui.onLocal("saves_settled", (wait) => wait.push(saving)),
    sdk.ui.onLocal("files_renamed", ({ to }) => {
      const path = currentFile && to(currentFile.path); // a file with unsaved text gets its new name in the next line already
      saveConflict.renamed(to);
      undoHere.renamed(to);
      box?.renamed(to);
      if (currentFile) currentFile.path = path;
      statusLeft.textContent = "";
      updateEditorHeader(sdk.getState());
    }),
    sdk.ui.onLocal("files_changed", async () => {
      await saving;
      const file = currentFile;
      if (!file || textarea.value !== file.originalContent) return; // with unsaved text, saving asks what to do
      const data = await sdk.files.read(file.path).catch(() => null);
      if (!data || file !== currentFile || data.content_hash === file.contentHash || textarea.value !== file.originalContent) return;
      await openFile(file.path, { fromDisk: true });
      statusLeft.textContent = `${file.path} was changed outside this editor. This is the new text`;
    }),
  ];
  const unsubMemOpen = sdk.ui.onLocal("mem_search_open", ({ query = "", scope = "all" } = {}) => {
    sdk.ui.openTab("kv_inspector");
    const inp = container.querySelector("#mem-search-input");
    if (inp) {
      inp.value = String(query || "");
      inp.focus();
      inp.scrollIntoView({ behavior: "smooth", block: "center" });
    }
    if (String(query || "").trim()) {
      runMemSearch(query, scope);
    }
  });
  const unsubPerf = sdk.onEvent("perf_sample", (ev) => {
    if (activeTab === "kv_inspector" && (ev?.category === "kvlink" || ev?.category === "dma" || ev?.cleared)) {
      loadKvWaterfallTelemetry();
    }
  });
  const unsubSwarmTick = sdk.onEvent("swarm_lane_tick", (tick) => {
    swarmGanttCtrl.applyTick(tick);
  });
  // A passage was hidden or is shown again, here or in another place of the page.
  let cutsKnown = "";
  async function lookAtCuts(st) {
    const now = JSON.stringify(st?.cuts || {});
    if (!box || now === cutsKnown) return;
    cutsKnown = now;
    const file = currentFile;
    const data = file && (await sdk.files.read(file.path).catch(() => null)); // gone: opening says so
    if (data && file === currentFile) box.setHidden(data.hidden_lines);
  }
  const unsubState = sdk.subscribe((st) => {
    updateEditorHeader(st);
    lookAtCuts(st);
    renderGutter();
    if (activeTab === "diff_tools") renderDiffAndT3(st);
    if (activeTab === "kv_inspector") renderKVInspector(st);
    if (activeTab === "timeline") timelineDawCtrl?.refresh();
    if (activeTab === "swarm") {
      renderSwarmPanel(st);
      if (!swarmRunning) refreshSwarmPlan({ silent: true });
    }
  });

  if (sdk.getState()?.lastSwarmGantt) {
    swarmGanttCtrl.hydrate(sdk.getState().lastSwarmGantt);
  }
  renderGutter();
  if (ctx?.activeFilePath) {
    openFile(ctx.activeFilePath);
  }

  return {
    unmount() {
      document.body.classList.remove("arena-cinema-mode", "arena-fullscreen-mode");
      arenaCtrl?.unmount();
      codingAbCtrl?.unmount();
      timelineDawCtrl?.destroy();
      sigkvCtrl?.unmount();
      swarmGanttCtrl?.destroy();
      closeCtxMenu();
      box?.destroy();
      document.removeEventListener("click", onDocClick);
      document.removeEventListener("keydown", onDocKey);
      unsubTab();
      unsubTheme();
      unsubOpen();
      unsubTabs.forEach((off) => off());
      unsubUndo();
      unsubMemOpen();
      unsubPerf();
      unsubSwarmTick();
      unsubState();
    },
  };
}

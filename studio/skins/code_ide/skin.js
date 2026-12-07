/**
 * KVLink Studio Default Skin: `code_ide`
 *
 * Features:
 *  - Code / Markdown Editor with line numbers, live KV sync gutter (T2 emerald / T1 sky / T0 purple / T4 violet)
 *  - Ctrl+S real save + instant Hot T2 GPU patch + optimistic revision check
 *  - Right-click or toolbar selection -> Excise from KV / Mount as Hot T2
 *  - Sandboxed Live HTML / Markdown Preview pane (CSP blocks remote beacons)
 *  - Diff & Ephemeral T3 Tool Output tab with TTL countdown + Pin button
 *  - Docked KV Inspector (64-tok GPU Page Explorer w/ text->page highlighting + 96 GiB VRAM Block Graph)
 *  - Registers WebMCP tools: ui.open_file, ui.highlight_lines, ui.set_preview, kv.highlight_pages
 */

const PREVIEW_CSP_META =
  `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:;">`;

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdownToHtml(md) {
  const lines = String(md || "").split("\n");
  const out = [];
  let inCode = false;
  let inList = false;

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
      out.push(`<p>${inlineFmt(raw)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  if (inCode) out.push("</code></pre>");

  return `<!DOCTYPE html><html><head><meta charset="utf-8">${PREVIEW_CSP_META}<style>
    body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:18px 24px;background:#0d1117;color:#e6edf3;line-height:1.62;max-width:900px;margin:0 auto;}
    a{color:#58a6ff;text-decoration:none;} a:hover{text-decoration:underline;}
    pre{background:#161b22;color:#e6edf3;padding:12px 14px;border-radius:8px;border:1px solid #30363d;overflow:auto;}
    code{font-family:ui-monospace,Menlo,monospace;background:rgba(110,118,129,0.28);color:#f0f6fc;padding:1px 5px;border-radius:4px;font-size:0.88em;}
    pre code{background:transparent;padding:0;}
    h1,h2,h3{border-bottom:1px solid #21262d;padding-bottom:6px;color:#f0f6fc;}
    hr{border:none;border-top:1px solid #30363d;margin:18px 0;}
    blockquote{margin:10px 0;padding:6px 14px;border-left:3px solid #38bdf8;background:rgba(56,189,248,0.08);color:#c9d1d9;border-radius:0 6px 6px 0;}
    table{width:100%;border-collapse:collapse;margin:14px 0;font-size:0.9em;}
    th,td{border:1px solid #30363d;padding:6px 10px;text-align:left;}
    th{background:#161b22;color:#f0f6fc;font-weight:600;}
    tr:nth-child(even) td{background:rgba(255,255,255,0.02);}
    .md-img-pill{display:inline-block;padding:2px 8px;border-radius:999px;background:#161b22;border:1px solid #30363d;color:#8b949e;font-size:0.84em;}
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

  container.innerHTML = `
    <div class="ide-root">
      <!-- Tab 1: Code / Markdown Editor -->
      <div class="ide-panel ${activeTab === "editor" ? "active" : ""}" data-ide-panel="editor">
        <div class="ide-toolbar">
          <div class="ide-toolbar-left">
            <span id="ide-filepath" class="ide-filepath">No file open — select one on the left</span>
            <span id="ide-tier-badge" class="badge">unmounted</span>
            <span id="ide-mode-badge" class="badge">ro</span>
          </div>
          <div class="ide-toolbar-right">
            <button id="ide-btn-mount-hot" class="btn btn-xs btn-emerald" title="Mount as Hot T2 on GPU">🔥 Hot T2</button>
            <button id="ide-btn-excise" class="btn btn-xs btn-danger" title="Excise selected text from GPU KV">✂ Excise Selection</button>
            <button id="ide-btn-preview" class="btn btn-xs" title="Preview HTML or Markdown">◉ Preview</button>
            <button id="ide-btn-save" class="btn btn-xs btn-accent" title="Save + Patch Hot T2 (Ctrl+S)">💾 Save (Ctrl+S)</button>
          </div>
        </div>
        <div class="ide-editor-wrap">
          <div id="ide-gutter" class="ide-gutter"></div>
          <textarea id="ide-textarea" class="ide-textarea" spellcheck="false" placeholder="Select a file from the left rail or ask the agent to open one via ui.open_file…"></textarea>
        </div>
        <div class="ide-statusbar">
          <span id="ide-status-left">Ready</span>
          <span id="ide-status-right">0 lines · 0 chars</span>
        </div>
      </div>

      <!-- Tab 2: Live HTML / Markdown Preview -->
      <div class="ide-panel ${activeTab === "preview" ? "active" : ""}" data-ide-panel="preview">
        <div class="ide-toolbar">
          <div class="ide-toolbar-left">
            <span id="preview-title" class="ide-filepath">Sandboxed Live Preview</span>
            <span class="badge badge-emerald">CSP Sandboxed</span>
          </div>
          <div class="ide-toolbar-right">
            <button id="preview-btn-file" class="btn btn-xs">Sync from Editor</button>
            <button id="preview-btn-demo" class="btn btn-xs btn-accent">HTML Demo</button>
          </div>
        </div>
        <iframe id="preview-iframe" class="preview-frame" sandbox="allow-scripts"></iframe>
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

      <!-- Tab 4: Docked KV Inspector (64-tok Page Explorer + 96 GiB VRAM Block Graph) -->
      <div class="ide-panel ${activeTab === "kv_inspector" ? "active" : ""}" data-ide-panel="kv_inspector">
        <div class="ide-scroll-pane">
          <div class="vram-card">
            <div class="section-hdr">
              <span>Physical GPU VRAM Block Graph</span>
              <button id="kv-btn-refresh-vram" class="btn btn-xs">↻ Refresh</button>
            </div>
            <div id="vram-graph-body"></div>
          </div>

          <div>
            <div class="section-hdr">
              <span>64-Token GPU Page Explorer (Click a Page to Inspect / Excise)</span>
            </div>
            <div id="kv-page-explorer" class="brick-list"></div>
          </div>
        </div>
      </div>
    </div>
  `;

  const textarea = container.querySelector("#ide-textarea");
  const gutter = container.querySelector("#ide-gutter");
  const statusLeft = container.querySelector("#ide-status-left");
  const statusRight = container.querySelector("#ide-status-right");
  const previewFrame = container.querySelector("#preview-iframe");

  function switchPanel(tabId) {
    activeTab = tabId;
    container.querySelectorAll(".ide-panel").forEach((p) => {
      p.classList.toggle("active", p.dataset.idePanel === tabId);
    });
    if (tabId === "preview") refreshPreview();
    if (tabId === "diff_tools") renderDiffAndT3(sdk.getState());
    if (tabId === "kv_inspector") renderKVInspector(sdk.getState());
  }

  function currentFileBrick(st) {
    if (!currentFile || !st) return null;
    return (st.activeBricks || []).find((b) => b.file === currentFile.path) || null;
  }

  function renderGutter() {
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
    const tierEl = container.querySelector("#ide-tier-badge");
    const modeEl = container.querySelector("#ide-mode-badge");
    if (!currentFile) {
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
    modeEl.textContent = currentFile.mode || "ro";
    modeEl.className = `badge ${currentFile.mode === "rw" ? "badge-emerald" : "badge-warn"}`;
  }

  async function openFile(relPath, { mountHot = false } = {}) {
    try {
      const data = await sdk.files.read(relPath);
      currentFile = {
        path: data.path,
        content: data.content,
        originalContent: data.content,
        revision: data.revision || 1,
        mode: data.mode,
        brick_id: data.brick_id,
        kv_tier: data.kv_tier,
      };
      highlightRange = null;
      textarea.value = data.content;
      statusLeft.textContent = `Opened ${data.path} (${data.est_tokens}t)`;
      if (mountHot) {
        await sdk.kv.promoteHot(data.path, true);
        await sdk.refreshState();
      }
      updateEditorHeader(sdk.getState());
      renderGutter();
      if (activeTab === "preview") refreshPreview();
      return { ok: true, path: data.path, revision: currentFile.revision };
    } catch (err) {
      statusLeft.textContent = `Open failed: ${err.message}`;
      return { ok: false, error: err.message };
    }
  }

  async function saveCurrentFile() {
    if (!currentFile) return;
    statusLeft.textContent = "Saving + patching Hot T2 on GPU…";
    try {
      const res = await sdk.files.write(currentFile.path, textarea.value, {
        autoMountHot: true,
        expectedRevision: currentFile.revision,
      });
      currentFile.originalContent = textarea.value;
      currentFile.revision = res.revision || currentFile.revision + 1;
      currentFile.brick_id = res.brick?.id || currentFile.brick_id;
      const ms = res.sync?.compose_ms !== undefined ? `${res.sync.compose_ms}ms` : "synced";
      statusLeft.textContent = `✓ Saved ${currentFile.path} · Hot T2 patched (${ms})`;
      await sdk.refreshState();
      if (activeTab === "preview") refreshPreview();
    } catch (err) {
      statusLeft.textContent = `Save error: ${err.message}`;
    }
  }

  async function exciseSelection() {
    if (!currentFile) return;
    const st = sdk.getState();
    const brick = currentFileBrick(st);
    if (!brick) {
      statusLeft.textContent = "Mount this file before excising a selection from KV.";
      return;
    }
    const start = textarea.selectionStart;
    const end = textarea.selectionEnd;
    if (start === end) {
      statusLeft.textContent = "Select a span of text in the editor to excise from KV.";
      return;
    }
    try {
      const res = await sdk.kv.exciseRange(brick.id, start, end, brick.rev);
      statusLeft.textContent = `✂ Excised ${res.removed_chars} chars from KV (${res.sync?.compose_ms ?? 0}ms)`;
      await sdk.refreshState();
    } catch (err) {
      statusLeft.textContent = `Excise failed: ${err.message}`;
    }
  }

  function refreshPreview() {
    const titleEl = container.querySelector("#preview-title");
    if (customPreviewHtml !== null) {
      titleEl.textContent = "Custom HTML Preview (WebMCP / Live)";
      previewFrame.srcdoc = wrapHtmlPreview(customPreviewHtml);
      return;
    }
    if (!currentFile) {
      titleEl.textContent = "Live Preview — open an .html or .md file";
      previewFrame.srcdoc = renderMarkdownToHtml("# KVLink Studio Live Preview\nOpen any `.html` or `.md` file in the editor, or click **HTML Demo** to render live interactive UI right beside the chat.");
      return;
    }
    const ext = (currentFile.path.split(".").pop() || "").toLowerCase();
    titleEl.textContent = `Preview: ${currentFile.path}`;
    if (ext === "html" || ext === "htm" || ext === "svg") {
      previewFrame.srcdoc = wrapHtmlPreview(textarea.value);
    } else {
      previewFrame.srcdoc = renderMarkdownToHtml(textarea.value);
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

  function renderKVInspector(st) {
    const vramEl = container.querySelector("#vram-graph-body");
    const vm = st?.vramMap || {};
    const gpu = vm.gpu || {};
    const totalMib = Math.max(1, gpu.total_mib || 97887);
    const wPct = Math.min(100, ((vm.weights_resident_mib || 0) / totalMib) * 100);
    const kvTotalMib = vm.kv_arena_mib || 0;
    const totalPages = Math.max(1, vm.total_kv_pages || 1);
    const usedPages = Math.max(0, totalPages - (vm.free_kv_pages || 0));
    const kvUsedMib = kvTotalMib * (usedPages / totalPages);
    const kvFreeMib = Math.max(0, kvTotalMib - kvUsedMib);
    const kvUsedPct = Math.min(100 - wPct, (kvUsedMib / totalMib) * 100);
    const kvFreePct = Math.min(100 - wPct - kvUsedPct, (kvFreeMib / totalMib) * 100);
    const rtPct = Math.min(100 - wPct - kvUsedPct - kvFreePct, ((vm.runtime_graphs_mib || 0) / totalMib) * 100);

    vramEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;font-size:11.5px;">
        <strong>${escHtml(gpu.name || "GPU 0")}</strong>
        <span class="muted-label">${((gpu.used_mib || 0) / 1024).toFixed(1)} / ${(totalMib / 1024).toFixed(1)} GiB (${gpu.util_pct || 0}% util)</span>
      </div>
      <div class="vram-bar" title="Resident Weights | Active/Cached KV | Free KV Arena | CUDA Runtime">
        <div class="vram-seg vram-weights" style="width:${wPct.toFixed(2)}%"></div>
        <div class="vram-seg vram-kv-used" style="width:${kvUsedPct.toFixed(2)}%"></div>
        <div class="vram-seg vram-kv-free" style="width:${kvFreePct.toFixed(2)}%"></div>
        <div class="vram-seg vram-runtime" style="width:${rtPct.toFixed(2)}%"></div>
      </div>
      <div class="vram-stats-grid">
        <div class="vram-stat"><div class="vram-stat-label">Weights</div><div class="vram-stat-val">${((vm.weights_resident_mib || 0) / 1024).toFixed(1)} GiB</div></div>
        <div class="vram-stat"><div class="vram-stat-label">KV Arena</div><div class="vram-stat-val">${(kvTotalMib / 1024).toFixed(1)} GiB</div></div>
        <div class="vram-stat"><div class="vram-stat-label">Cached Pages</div><div class="vram-stat-val">${vm.cached_kv_pages || 0} / ${vm.total_kv_pages || 0}</div></div>
        <div class="vram-stat"><div class="vram-stat-label">Snapshots</div><div class="vram-stat-val">${vm.free_snapshots || 0} / ${vm.snapshot_capacity || 0}</div></div>
      </div>
    `;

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
            ? `
            <div class="page-detail-box">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span>Page #${selectedPageDetail.pageIndex} · Lines ${selectedPageDetail.l0}–${selectedPageDetail.l1} · chars ${selectedPageDetail.c0}..${selectedPageDetail.c1}</span>
                <span style="display:flex;gap:4px;">
                  ${b.file ? `<button class="btn btn-xs" data-jump-file="${escHtml(b.file)}" data-l0="${selectedPageDetail.l0}" data-l1="${selectedPageDetail.l1}">Jump to Lines</button>` : ""}
                  ${b.tier !== "T0" ? `<button class="btn btn-xs btn-danger" data-excise-page="${escHtml(b.id)}" data-c0="${selectedPageDetail.c0}" data-c1="${selectedPageDetail.c1}" data-rev="${b.rev || 1}">✂ Excise Page</button>` : ""}
                </span>
              </div>
              <div class="muted-label" style="margin-top:4px;">${escHtml(selectedPageDetail.preview)}</div>
            </div>
          `
            : "";

        return `
          <div class="page-brick-block">
            <div class="brick-card-top">
              <strong>${escHtml(b.title)}</strong>
              <span class="badge badge-${escHtml(b.tier)}">${escHtml(b.tier)} · ${info ? `${info.pages}p / ${info.tokens}t` : `${b.tokens}t`}</span>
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
        };
        renderKVInspector(sdk.getState());
      });
    });

    expEl.querySelectorAll("[data-jump-file]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await openFile(btn.dataset.jumpFile);
        highlightRange = { startLine: Number(btn.dataset.l0), endLine: Number(btn.dataset.l1), label: "KV Page" };
        renderGutter();
        sdk.ui.openTab("editor");
      });
    });

    expEl.querySelectorAll("[data-excise-page]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await sdk.kv.exciseRange(btn.dataset.excisePage, Number(btn.dataset.c0), Number(btn.dataset.c1), Number(btn.dataset.rev));
        selectedPageDetail = null;
        await sdk.refreshState();
      });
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
    menu.innerHTML = `
      <button class="ide-ctx-btn" data-act="excise">✂ Excise Selection from KV</button>
      <button class="ide-ctx-btn" data-act="hot">🔥 Mount File as Hot T2</button>
      <button class="ide-ctx-btn" data-act="save">💾 Save & Patch GPU (Ctrl+S)</button>
    `;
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
  document.addEventListener("click", onDocClick);

  // Editor events & Ctrl+S
  textarea.addEventListener("input", () => {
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
    }
  });

  container.querySelector("#ide-btn-save").addEventListener("click", () => saveCurrentFile());
  container.querySelector("#ide-btn-excise").addEventListener("click", () => exciseSelection());
  container.querySelector("#ide-btn-mount-hot").addEventListener("click", async () => {
    if (!currentFile) return;
    await sdk.kv.promoteHot(currentFile.path, true);
    await sdk.refreshState();
  });
  container.querySelector("#ide-btn-preview").addEventListener("click", () => {
    customPreviewHtml = null;
    sdk.ui.openTab("preview");
    refreshPreview();
  });

  container.querySelector("#preview-btn-file").addEventListener("click", () => {
    customPreviewHtml = null;
    refreshPreview();
  });
  container.querySelector("#preview-btn-demo").addEventListener("click", () => {
    customPreviewHtml = `<div style="font-family:sans-serif;padding:24px;background:#0f172a;color:#e2e8f0;min-height:100vh;">
      <h2 style="color:#34d399;margin-top:0;">KVLink Studio Live Sandboxed Preview</h2>
      <p>HTML, CSS, and interactive JS run inside a CSP-sandboxed iframe with zero access to <code>X-Studio-Human-Token</code> or remote beacons.</p>
      <button id="demo-btn" style="padding:8px 14px;border-radius:6px;border:none;background:#38bdf8;color:#0b0e14;font-weight:600;cursor:pointer;">Test Interactive Counter: 0</button>
      <script>let c=0;document.getElementById('demo-btn').onclick=function(){this.textContent='Test Interactive Counter: '+(++c);};<\/script>
    </div>`;
    refreshPreview();
  });

  container.querySelector("#kv-btn-refresh-vram").addEventListener("click", async () => {
    await sdk.refreshState();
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
        highlightRange = {
          startLine: Math.max(1, Number(start_line)),
          endLine: Math.max(Number(start_line), Number(end_line)),
          label: label || "Highlighted by Agent",
        };
        sdk.ui.openTab("editor");
        renderGutter();
        textarea.scrollTop = Math.max(0, (highlightRange.startLine - 4) * 18.6);
        gutter.scrollTop = textarea.scrollTop;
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
  const unsubOpen = sdk.ui.onLocal("open_file", ({ path }) => {
    sdk.ui.openTab("editor");
    openFile(path);
  });
  const unsubState = sdk.subscribe((st) => {
    updateEditorHeader(st);
    renderGutter();
    if (activeTab === "diff_tools") renderDiffAndT3(st);
    if (activeTab === "kv_inspector") renderKVInspector(st);
  });

  renderGutter();

  return {
    unmount() {
      closeCtxMenu();
      document.removeEventListener("click", onDocClick);
      unsubTab();
      unsubOpen();
      unsubState();
    },
  };
}

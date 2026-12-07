/**
 * KVLink Studio 3-Pane Daily-Driver Shell
 *
 * Hosts:
 *  - Left Rail: Files (guardrail badges + KV tier dots), Lenses/Active Bus/Vault, Threads, Guardrails, MCP/WebMCP
 *  - Center Chat: 1-line Context Ribbon, Shell-Chrome Approval Queue, Undo Breadcrumbs, Streaming Chat w/ @file/-brick//lens
 *  - Right Workbench: Dynamic Skin Loader (trusted module OR sandboxed iframe microfrontend) + Tab Strip
 */

import { createStudioSDK } from "/studio-sdk.js";

const sdk = createStudioSDK();

let cachedFiles = [];
let expandedDirs = new Set();
let activeFilePath = null;
let mountedSkin = null;
let loadedSkinId = null;
let activeTabId = null;
let activeSkinStyleEl = null;

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTokens(n) {
  if (!n) return "0";
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;
}

function updateLoopPill(loop) {
  const lp = $("#loop-pill");
  if (!lp) return;
  if (!loop || (loop.p_loop === undefined && loop.p_loop === null && !loop.triggered)) {
    return;
  }
  lp.classList.remove("hidden");
  const pVal = loop.p_loop !== null && loop.p_loop !== undefined ? Number(loop.p_loop).toFixed(2) : "—";
  const triggered = Boolean(loop.triggered || loop.nudge_close_think);
  lp.textContent = triggered ? `⚠ p_loop ${pVal} · nudge_close_think` : `p_loop ${pVal}`;
  lp.className = `pill ${triggered ? "pill-loop-alert" : "pill-loop-ok"}`;
  lp.title = `Over-Thinking Sensor (5.25 KiB) · peak=${loop.peak_p_loop ?? pVal} · hits=${loop.consec_hits ?? 0} · mode=${loop.mode || "monitor"}`;
}

function showBreadcrumb(text, undoEventId = null) {
  const bar = $("#breadcrumb-bar");
  bar.classList.remove("hidden");
  bar.innerHTML = `
    <span>${esc(text)}</span>
    <span style="display:flex;gap:6px;align-items:center;">
      ${undoEventId ? `<button class="btn btn-xs" id="bc-undo-btn">↶ Undo</button>` : ""}
      <button class="btn btn-xs" id="bc-close-btn">✕</button>
    </span>
  `;
  bar.querySelector("#bc-close-btn")?.addEventListener("click", () => bar.classList.add("hidden"));
  bar.querySelector("#bc-undo-btn")?.addEventListener("click", async () => {
    await sdk.events.undo(undoEventId);
    bar.classList.add("hidden");
  });
}

// ---------------------------------------------------------------------------
// Left Rail Renderers
// ---------------------------------------------------------------------------

async function loadFilesList() {
  try {
    const q = ($("#file-filter")?.value || "").trim();
    const res = await sdk.files.list(q);
    cachedFiles = res.files || [];
    renderFilesList();
  } catch (err) {
    $("#file-tree").innerHTML = `<div class="muted-label">Failed to load files: ${esc(err.message)}</div>`;
  }
}

function expandAncestors(filePath) {
  if (!filePath || !filePath.includes("/")) return;
  const parts = filePath.split("/");
  let acc = "";
  for (let i = 0; i < parts.length - 1; i++) {
    acc = acc ? `${acc}/${parts[i]}` : parts[i];
    expandedDirs.add(acc);
  }
}

function buildFileTree(files, mountedByPath) {
  const root = {
    name: "",
    path: "",
    kind: "dir",
    dirs: new Map(),
    files: [],
    totalFiles: 0,
    mountedCount: 0,
    hasHot: false,
  };

  for (const f of files) {
    const parts = String(f.path || "").split("/").filter(Boolean);
    if (!parts.length) continue;
    const brick = mountedByPath.get(f.path);
    const isMounted = Boolean(brick);
    const isHot = brick?.tier === "T2";

    let cur = root;
    cur.totalFiles += 1;
    if (isMounted) cur.mountedCount += 1;
    if (isHot) cur.hasHot = true;

    for (let i = 0; i < parts.length - 1; i++) {
      const seg = parts[i];
      const dirPath = cur.path ? `${cur.path}/${seg}` : seg;
      let child = cur.dirs.get(seg);
      if (!child) {
        child = {
          name: seg,
          path: dirPath,
          kind: "dir",
          dirs: new Map(),
          files: [],
          totalFiles: 0,
          mountedCount: 0,
          hasHot: false,
        };
        cur.dirs.set(seg, child);
      }
      child.totalFiles += 1;
      if (isMounted) child.mountedCount += 1;
      if (isHot) child.hasHot = true;
      cur = child;
    }

    cur.files.push({
      name: parts[parts.length - 1],
      path: f.path,
      kind: "file",
      file: f,
      brick,
    });
  }
  return root;
}

function collectAllDirPaths(node, out = []) {
  for (const dir of node.dirs.values()) {
    out.push(dir.path);
    collectAllDirPaths(dir, out);
  }
  return out;
}

function renderIndentGuides(depth) {
  if (depth <= 0) return "";
  let html = `<span class="tree-guides">`;
  for (let d = 0; d < depth; d++) {
    html += `<span class="tree-guide" style="left:${13 + d * 14}px;"></span>`;
  }
  html += `</span>`;
  return html;
}

function renderFilesList() {
  const host = $("#file-tree");
  const st = sdk.getState();
  const mountedByPath = new Map((st?.activeBricks || []).filter((b) => b.file).map((b) => [b.file, b]));
  const filterQuery = ($("#file-filter")?.value || "").trim();

  if (!cachedFiles.length) {
    host.innerHTML = `<div class="muted-label" style="padding:8px;">No matching files</div>`;
    return;
  }

  const tree = buildFileTree(cachedFiles, mountedByPath);
  const rows = [];

  const renderNode = (dirNode, depth) => {
    const sortedDirs = Array.from(dirNode.dirs.values()).sort((a, b) => a.name.localeCompare(b.name));
    const sortedFiles = [...dirNode.files].sort((a, b) => a.name.localeCompare(b.name));

    for (const d of sortedDirs) {
      const isOpen = Boolean(filterQuery) || expandedDirs.has(d.path);
      const padLeft = 6 + depth * 14;
      const mountedBadge = d.mountedCount
        ? `<span class="badge ${d.hasHot ? "badge-T2" : "badge-T1"}" title="${d.mountedCount} mounted KV brick(s)">${d.mountedCount} KV</span>`
        : "";
      rows.push(`
        <div class="tree-folder-row" role="treeitem" aria-expanded="${isOpen ? "true" : "false"}" data-dir="${esc(d.path)}" style="padding-left:${padLeft}px;">
          ${renderIndentGuides(depth)}
          <div class="file-row-main">
            <span class="tree-chevron">${isOpen ? "▾" : "▸"}</span>
            <span class="tree-folder-icon">${isOpen ? "📂" : "📁"}</span>
            <span class="tree-folder-name" title="${esc(d.path)}">${esc(d.name)}</span>
          </div>
          <span class="tree-folder-meta">
            ${mountedBadge}
            <span class="tree-count">${d.totalFiles}</span>
          </span>
        </div>
      `);
      if (isOpen) {
        renderNode(d, depth + 1);
      }
    }

    for (const entry of sortedFiles) {
      const f = entry.file;
      const b = entry.brick;
      const tier = b ? b.tier : "";
      const modeIcon = f.mode === "ro" ? "🔒" : f.mode === "confirm_write" ? "🛡️" : "";
      const padLeft = 18 + depth * 14;
      const isActive = activeFilePath === f.path;
      rows.push(`
        <div class="file-row ${isActive ? "active" : ""}" role="treeitem" data-path="${esc(f.path)}" style="padding-left:${padLeft}px;">
          ${renderIndentGuides(depth)}
          <div class="file-row-main">
            <span class="tier-dot ${esc(tier)}" title="${tier ? `Mounted ${tier}` : "Not mounted"}"></span>
            <span class="file-path" title="${esc(f.path)}">${esc(entry.name)}</span>
          </div>
          <span style="display:flex;align-items:center;gap:4px;flex-shrink:0;">
            ${modeIcon ? `<span title="Guardrail mode: ${esc(f.mode)}">${modeIcon}</span>` : ""}
            ${
              b
                ? `<span class="badge badge-${esc(tier)}">${esc(tier)}</span>`
                : `<button class="btn btn-xs file-mount-btn" data-mount="${esc(f.path)}" title="Mount to GPU KV">+</button>`
            }
          </span>
        </div>
      `);
    }
  };

  renderNode(tree, 0);
  host.innerHTML = rows.join("");

  host.querySelectorAll(".tree-folder-row").forEach((row) => {
    row.addEventListener("click", () => {
      const dir = row.dataset.dir;
      if (expandedDirs.has(dir)) {
        expandedDirs.delete(dir);
      } else {
        expandedDirs.add(dir);
      }
      renderFilesList();
    });
  });

  host.querySelectorAll(".file-row").forEach((row) => {
    row.addEventListener("click", (ev) => {
      if (ev.target.closest(".file-mount-btn")) return;
      const p = row.dataset.path;
      activeFilePath = p;
      expandAncestors(p);
      renderFilesList();
      sdk.ui.emitLocal("open_file", { path: p });
    });
  });

  host.querySelectorAll(".file-mount-btn").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const p = btn.dataset.mount;
      try {
        await sdk.kv.mountFile(p, "T1");
        showBreadcrumb(`Mounted ${p} onto GPU KV bus`);
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`Mount failed: ${err.message}`);
      }
    });
  });
}

function renderLensesAndBricks(st) {
  $("#bus-rev-badge").textContent = `rev ${st.busRevision || 1}`;
  const activeHost = $("#active-bricks-list");
  const bricks = st.activeBricks || [];
  if (!bricks.length) {
    activeHost.innerHTML = `<div class="muted-label">No active bricks mounted.</div>`;
  } else {
    activeHost.innerHTML = bricks
      .map((b) => {
        const ttlBadge =
          b.tier === "T3" && b.ttl_turns
            ? `<span class="badge badge-warn">TTL ${Math.max(0, b.ttl_turns - (b.age_turns || 0))}t</span>`
            : "";
        return `
          <div class="brick-card">
            <div class="brick-card-top">
              <span class="brick-title" title="${esc(b.file || b.title)}">${esc(b.title)}</span>
              <span class="badge badge-${esc(b.tier)}">${esc(b.tier)}</span>
            </div>
            <div class="brick-card-meta">
              <span>${fmtTokens(b.tokens)} tok · rev v${b.rev || 1} · <span class="badge badge-res">${esc(b.residency || "VRAM_ACTIVE")}</span> ${ttlBadge}</span>
              <span style="display:flex;gap:3px;">
                ${b.tier === "T3" ? `<button class="btn btn-xs" data-pin="${esc(b.id)}">📌</button>` : ""}
                ${b.tier !== "T0" ? `<button class="btn btn-xs" data-evict="${esc(b.id)}" title="Evict to T4 Vault">✕</button>` : ""}
              </span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  activeHost.querySelectorAll("[data-evict]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.kv.evict(btn.dataset.evict);
      await sdk.refreshState();
    });
  });
  activeHost.querySelectorAll("[data-pin]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.kv.pin(btn.dataset.pin, true);
      await sdk.refreshState();
    });
  });

  // T4 Vault
  const vault = st.vaultBricks || [];
  $("#vault-count").textContent = String(vault.length);
  const vaultHost = $("#vault-bricks-list");
  vaultHost.innerHTML = vault.length
    ? vault
        .map(
          (v) => `
      <div class="brick-card">
        <div class="brick-card-top">
          <span class="brick-title">${esc(v.title)}</span>
          <button class="btn btn-xs btn-accent" data-recall="${esc(v.id)}">Recall</button>
        </div>
        <div class="brick-card-meta"><span>${fmtTokens(v.tokens)} tok · ${esc(v.residency || "TEXT_ONLY")}</span></div>
      </div>
    `
        )
        .join("")
    : `<div class="muted-label">Vault empty.</div>`;

  vaultHost.querySelectorAll("[data-recall]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.kv.mountEntity(btn.dataset.recall, "T1");
      await sdk.refreshState();
    });
  });

  // Lenses list & selector
  const lenses = st.lenses || [];
  const activeLensId = st.activeLens?.id || "code_default";
  const lensSelect = $("#lens-select");
  lensSelect.innerHTML = lenses
    .map((l) => `<option value="${esc(l.id)}" ${l.id === activeLensId ? "selected" : ""}>${esc(l.name)}</option>`)
    .join("");

  const lensesHost = $("#lenses-list");
  lensesHost.innerHTML = lenses
    .map(
      (l) => `
    <div class="brick-card">
      <div class="brick-card-top">
        <span class="brick-title">${esc(l.name)}</span>
        ${
          l.id === activeLensId
            ? `<span class="badge badge-emerald">Active</span>`
            : `<button class="btn btn-xs" data-lens="${esc(l.id)}">Activate</button>`
        }
      </div>
      <div class="brick-card-meta">
        <span>${(l.mounted_ids || []).length} T1 · ${l.hot_id ? "1 Hot T2" : "0 Hot"}</span>
      </div>
    </div>
  `
    )
    .join("");

  lensesHost.querySelectorAll("[data-lens]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.lenses.activate(btn.dataset.lens);
      await sdk.refreshState();
    });
  });
}

function renderThreads(st) {
  const host = $("#threads-list");
  const threads = st.threads || [];
  host.innerHTML = threads
    .map(
      (t) => `
    <div class="brick-card" style="cursor:pointer;${t.id === st.activeThreadId ? "border-color: var(--accent);" : ""}" data-tid="${esc(t.id)}">
      <div class="brick-card-top">
        <span class="brick-title">${esc(t.title)}</span>
        <span class="badge">${(t.turns || []).length}t</span>
      </div>
      <div class="brick-card-meta">
        <span>${t.parent_id ? `fork ← ${esc(t.parent_id)}` : "root thread"}</span>
      </div>
    </div>
  `
    )
    .join("");

  host.querySelectorAll("[data-tid]").forEach((card) => {
    card.addEventListener("click", async () => {
      await sdk.chat.selectThread(card.dataset.tid);
      await sdk.refreshState();
    });
  });
}

function renderGuardrails(st) {
  const gs = st.guardrailsSummary || {};
  $("#guardrails-summary").innerHTML = `
    <div><strong>Default mode:</strong> <span class="badge">${esc(gs.default_file_mode || "ro")}</span></div>
    <div><strong>Deny patterns:</strong> <code>${esc((gs.deny_patterns || []).join(", "))}</code></div>
    <div><strong>Deny tags:</strong> <code>${esc((gs.deny_tags || []).join(", "))}</code></div>
    <div><strong>WebMCP auto:</strong> ${(gs.webmcp_policy?.auto || []).length} · <strong>confirm:</strong> ${(gs.webmcp_policy?.confirm || []).length} · <strong>deny:</strong> ${(gs.webmcp_policy?.deny || []).length}</div>
  `;

  const audits = st.recentAudit || [];
  $("#audit-log-list").innerHTML = audits.length
    ? audits
        .slice(-10)
        .reverse()
        .map(
          (a) => `
      <div class="audit-item">
        <span class="badge ${a.decision === "deny" ? "badge-danger" : "badge-emerald"}">${esc(a.decision)}</span>
        <span>${esc(a.event)}</span> · <span>${esc(a.target)}</span>
        <div class="muted-label">${esc(a.reason)}</div>
      </div>
    `
        )
        .join("")
    : `<div class="muted-label">No audit events recorded yet.</div>`;
}

function renderToolsList(st) {
  const tools = st.webmcpTools || [];
  const host = $("#tools-list");
  host.innerHTML = tools.length
    ? tools
        .map(
          (t) => `
      <div class="brick-card">
        <div class="brick-card-top">
          <span class="brick-title"><code>${esc(t.name)}</code></span>
          <span class="badge ${t.policy_tier === "auto" ? "badge-emerald" : "badge-warn"}">${esc(t.policy_tier)}</span>
        </div>
        <div class="muted-label">${esc(t.description)}</div>
      </div>
    `
        )
        .join("")
    : `<div class="muted-label">No WebMCP tools registered yet.</div>`;
}

// ---------------------------------------------------------------------------
// Center Chat, Context Ribbon & Shell-Chrome Approvals
// ---------------------------------------------------------------------------

function renderContextRibbon(st) {
  const bricks = st.activeBricks || [];
  const hasT0 = bricks.some((b) => b.tier === "T0");
  const hot = bricks.find((b) => b.tier === "T2");
  const lm = st.lastMount || {};
  const parts = [];
  if (hasT0) parts.push("🗺 Anchor");
  parts.push(`${bricks.length} Brick${bricks.length === 1 ? "" : "s"}`);
  if (hot) parts.push(`🔥 ${hot.title}`);
  $("#ribbon-text").textContent = parts.join(" · ");
  $("#ribbon-metrics").textContent = `${fmtTokens(lm.total_tokens || 0)} / 196k · ${Number(lm.compose_ms || 0).toFixed(1)}ms`;
}

function renderApprovalsChrome(st) {
  const host = $("#approval-chrome");
  const pending = st.pendingApprovals || [];
  if (!pending.length) {
    host.classList.add("hidden");
    host.innerHTML = "";
    return;
  }
  host.classList.remove("hidden");
  host.innerHTML = pending
    .map(
      (a) => `
    <div class="approval-card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>🛡️ Approval Required: <code>${esc(a.tool_name)}</code></strong>
        <span class="badge badge-warn">${esc(a.call_id)}</span>
      </div>
      <pre>${esc(JSON.stringify(a.arguments, null, 2))}</pre>
      <div style="display:flex;gap:6px;justify-content:flex-end;">
        <button class="btn btn-xs btn-danger" data-apr-reject="${esc(a.id)}" data-call="${esc(a.call_id)}" data-sha="${esc(a.args_sha256)}">Reject</button>
        <button class="btn btn-xs btn-emerald" data-apr-ok="${esc(a.id)}" data-call="${esc(a.call_id)}" data-sha="${esc(a.args_sha256)}">Approve (Human Token)</button>
      </div>
    </div>
  `
    )
    .join("");

  host.querySelectorAll("[data-apr-ok]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.events.resolveApproval(btn.dataset.aprOk, btn.dataset.call, btn.dataset.sha, true);
      await sdk.refreshState();
    });
  });
  host.querySelectorAll("[data-apr-reject]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.events.resolveApproval(btn.dataset.aprReject, btn.dataset.call, btn.dataset.sha, false);
      await sdk.refreshState();
    });
  });
}

function renderChatMarkdown(text) {
  const lines = String(text || "").trim().split("\n");
  const out = [];
  let inCode = false;
  let inList = false;

  const fmtInline = (s) =>
    esc(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  for (const raw of lines) {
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
      out.push(esc(raw) + "\n");
      continue;
    }
    const h = raw.match(/^(#{1,4})\s+(.*)$/);
    if (h) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(`<h4>${fmtInline(h[2])}</h4>`);
      continue;
    }
    const li = raw.match(/^\s*[-*]\s+(.*)$/);
    if (li) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${fmtInline(li[1])}</li>`);
      continue;
    }
    if (inList && !raw.trim()) {
      out.push("</ul>");
      inList = false;
    }
    if (raw.trim()) {
      out.push(`<p>${fmtInline(raw)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  if (inCode) out.push("</code></pre>");
  return out.join("");
}

function renderChatHistory(st) {
  const thr = (st.threads || []).find((t) => t.id === st.activeThreadId);
  const turns = thr?.turns || [];
  const host = $("#chat-messages");
  if (!turns.length) return;

  host.innerHTML = turns
    .map((t) => {
      const r = t.receipt || {};
      return `
        <div class="msg-turn ${t.paged_out ? "paged-out" : ""}">
          <div class="msg-bubble msg-user">${esc(t.user)}</div>
          <div class="msg-bubble msg-assistant">
            <div class="assistant-md">${renderChatMarkdown(t.assistant)}</div>
            <div class="turn-footer">
              <span>${r.ttft_ms ? `TTFT ${r.ttft_ms}ms · ` : ""}${r.decode_tps ? `${r.decode_tps} tok/s · ` : ""}${r.completion_tokens || 0}t · max ${r.max_tokens || 65536}${r.cutoff ? " · ⚠ CUTOFF" : ""}</span>
              <div class="turn-actions">
                ${!t.paged_out ? `<button class="btn btn-xs" data-pageout="${esc(t.id)}">☁ Page Out</button>` : `<span class="badge badge-T4">Paged to Vault</span>`}
                <button class="btn btn-xs" data-saveep="${esc(t.id)}">📦 Episode</button>
              </div>
            </div>
          </div>
        </div>
      `;
    })
    .join("");

  host.querySelectorAll("[data-pageout]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.chat.pageOut(btn.dataset.pageout, false);
      await sdk.refreshState();
    });
  });
  host.querySelectorAll("[data-saveep]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.chat.pageOut(btn.dataset.saveep, true);
      showBreadcrumb("Saved turn as verbatim Episode in T4 Vault");
      await sdk.refreshState();
    });
  });
  host.scrollTop = host.scrollHeight;
}

async function sendChatMessage() {
  const input = $("#chat-input");
  const msg = (input.value || "").trim();
  if (!msg) return;
  input.value = "";
  $("#composer-autocomplete").classList.add("hidden");

  const host = $("#chat-messages");
  const welcome = host.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const turnEl = document.createElement("div");
  turnEl.className = "msg-turn";
  turnEl.innerHTML = `
    <div class="msg-bubble msg-user">${esc(msg)}</div>
    <div class="msg-bubble msg-assistant">
      <details class="think-details hidden"><summary>Thinking trace (<span class="think-count">0</span>t)</summary><div class="think-body"></div></details>
      <div class="assistant-content"><span class="muted-label">Mounting GPU KV bus…</span></div>
      <div class="turn-footer"><span class="stream-meta">Streaming…</span></div>
    </div>
  `;
  host.appendChild(turnEl);
  host.scrollTop = host.scrollHeight;

  const thinkDetails = turnEl.querySelector(".think-details");
  const thinkBody = turnEl.querySelector(".think-body");
  const thinkCount = turnEl.querySelector(".think-count");
  const contentEl = turnEl.querySelector(".assistant-content");
  const metaEl = turnEl.querySelector(".stream-meta");
  let startedContent = false;
  let contentAcc = "";

  try {
    await sdk.chat.send(
      msg,
      {
        inline_commands(d) {
          const acts = d.actions || [];
          showBreadcrumb(`Inline commands: ${acts.map((a) => `${a.cmd}:${a.target}`).join(", ")}`);
          const kqlAct = acts.find((a) => a.cmd === "kql");
          if (kqlAct) {
            if (kqlAct.ok) {
              const preview = JSON.stringify((kqlAct.rows || []).slice(0, 10), null, 2);
              contentEl.innerHTML = `<div class="assistant-md"><p><strong>KQL Result</strong> (${kqlAct.total} rows)</p><pre><code>${esc(preview)}</code></pre></div>`;
            } else {
              contentEl.textContent = `KQL Error: ${kqlAct.error}`;
            }
          }
        },
        mount(d) {
          metaEl.textContent = `Mounted ${fmtTokens(d.total_tokens)}t (${d.total_pages}p) in ${Number(d.compose_ms || 0).toFixed(1)}ms`;
        },
        think(d) {
          thinkDetails.classList.remove("hidden");
          thinkBody.textContent += d.delta || "";
          thinkCount.textContent = String(d.tokens || 0);
          host.scrollTop = host.scrollHeight;
        },
        content(d) {
          if (!startedContent) {
            startedContent = true;
            contentEl.textContent = "";
          }
          contentAcc += d.delta || "";
          contentEl.textContent = contentAcc;
          host.scrollTop = host.scrollHeight;
        },
        entropy(d) {
          $("#entropy-pill").textContent = `H20 ${d.h20}`;
        },
        loop_telemetry(d) {
          updateLoopPill(d);
        },
        tool_call(d) {
          showBreadcrumb(`🤖 Agent invoked ${d.name}(${JSON.stringify(d.arguments)})`);
        },
        error(d) {
          contentEl.textContent = `Error: ${d.error}`;
        },
        done(d) {
          if (d.inline_only) {
            const kqlAct = (d.actions || []).find((a) => a.cmd === "kql");
            if (kqlAct) {
              metaEl.textContent = kqlAct.ok ? `KQL · ${kqlAct.total} rows` : "KQL error";
            } else {
              contentEl.textContent = "Applied inline KV commands.";
              metaEl.textContent = "Inline KV command applied";
            }
          } else if (contentAcc.trim()) {
            contentEl.classList.add("assistant-md");
            contentEl.innerHTML = renderChatMarkdown(contentAcc);
          }
          const r = d.turn?.receipt;
          if (r) {
            if (r.kvlink_loop) updateLoopPill(r.kvlink_loop);
            const loopStr = r.p_loop !== null && r.p_loop !== undefined ? ` · p_loop ${Number(r.p_loop).toFixed(2)}` : "";
            metaEl.textContent = `TTFT ${r.ttft_ms}ms · ${r.decode_tps} tok/s · ${r.completion_tokens}t · compose ${r.compose_ms}ms${loopStr}`;
          }
        },
      },
      { enableTools: $("#chk-enable-tools")?.checked }
    );
  } catch (err) {
    contentEl.textContent = `Error: ${err.message}`;
  }
}

// ---------------------------------------------------------------------------
// Dynamic Skin Loader (Trusted Module OR Sandboxed Iframe)
// ---------------------------------------------------------------------------

async function mountSkin(skinManifest) {
  if (!skinManifest || loadedSkinId === skinManifest.id) return;
  const hostEl = $("#skin-mount-host");
  const tabbarEl = $("#skin-tabbar");

  if (mountedSkin && typeof mountedSkin.unmount === "function") {
    try {
      mountedSkin.unmount();
    } catch (err) {
      console.error("Skin unmount error:", err);
    }
  }
  if (activeSkinStyleEl) {
    activeSkinStyleEl.remove();
    activeSkinStyleEl = null;
  }
  sdk.webmcp.clearSkinTools(loadedSkinId);
  loadedSkinId = skinManifest.id;

  const tabs = skinManifest.slots?.workbench_tabs || [];
  activeTabId = tabs[0]?.id || "main";
  tabbarEl.innerHTML = tabs
    .map(
      (t, idx) =>
        `<button class="wb-tab ${idx === 0 ? "active" : ""}" data-wb-tab="${esc(t.id)}">${esc(t.icon || "")} ${esc(t.label)}</button>`
    )
    .join("");

  const selectTab = (tabId) => {
    activeTabId = tabId;
    tabbarEl.querySelectorAll(".wb-tab").forEach((el) => {
      el.classList.toggle("active", el.dataset.wbTab === tabId);
    });
    sdk.ui.emitLocal("tab_changed", { tabId });
  };

  tabbarEl.querySelectorAll(".wb-tab").forEach((el) => {
    el.addEventListener("click", () => selectTab(el.dataset.wbTab));
  });

  sdk.ui.onLocal("open_tab", ({ tabId }) => {
    if (tabs.some((t) => t.id === tabId)) selectTab(tabId);
  });

  // Host-decided trust: external/iframe skins ALWAYS run sandboxed!
  if (skinManifest.trust_mode === "iframe") {
    const entry = `${skinManifest.base_url}/${skinManifest.iframe_entry || "preview.html"}`;
    mountedSkin = sdk.iframeHost.mountSandboxedSkin(hostEl, entry, skinManifest);
    return;
  }

  // Load scoped skin CSS
  const cssLink = document.createElement("link");
  cssLink.rel = "stylesheet";
  cssLink.href = `${skinManifest.base_url}/styles.css`;
  document.head.appendChild(cssLink);
  activeSkinStyleEl = cssLink;

  hostEl.innerHTML = "";
  const mod = await import(`${skinManifest.base_url}/skin.js`);
  mountedSkin = await mod.mount(sdk, hostEl, { manifest: skinManifest, activeTabId });
  await sdk.webmcp.flushTools(skinManifest.id);
}

// ---------------------------------------------------------------------------
// Top-Level Boot & Wiring
// ---------------------------------------------------------------------------

function renderShell(st) {
  if (!st) return;
  $("#workspace-pill").textContent = st.workspace_name || "workspace";

  const bp = $("#backend-pill");
  if (st.adapter?.live) {
    bp.className = "pill pill-status live";
    bp.textContent = `● ${st.adapter.adapter} · ${st.adapter.model_id || "ready"}`;
  } else {
    bp.className = "pill pill-status offline";
    bp.textContent = `○ ${st.adapter?.adapter || "backend"} offline`;
  }

  const rp = st.runtimeParams || {};
  const dpoSlider = $("#dpo-scale-slider");
  const dpoVal = $("#dpo-scale-val");
  const dpoBadge = $("#dpo-mode-badge");
  if (dpoSlider && dpoVal) {
    const val = Number(rp.dpo_scale ?? 0.35);
    dpoSlider.value = val.toFixed(2);
    dpoVal.textContent = val.toFixed(2);
  }
  if (dpoBadge) {
    if (rp.supports_live_dpo_scale) {
      dpoBadge.textContent = "live";
      dpoBadge.className = "badge badge-emerald";
      dpoBadge.title = rp.dpo_scale_note || "Live query adapter scaling supported";
    } else {
      dpoBadge.textContent = "baked core · v4 pending";
      dpoBadge.className = "badge badge-warn";
      dpoBadge.title = rp.dpo_scale_note || "Pre-compiled signed Flare CUDA-graph core; live scaling pending v4 export";
    }
  }

  const skins = st.skins || [];
  const skinSelect = $("#skin-select");
  skinSelect.innerHTML = skins
    .map(
      (sk) =>
        `<option value="${esc(sk.id)}" ${sk.id === st.skinId ? "selected" : ""}>${esc(sk.name)}${sk.trust_mode === "iframe" ? " [sandbox]" : ""}</option>`
    )
    .join("");

  const activeManifest = skins.find((s) => s.id === st.skinId) || skins[0];
  if (activeManifest && activeManifest.id !== loadedSkinId) {
    mountSkin(activeManifest).catch((err) => console.error("Failed to mount skin:", err));
  }

  renderFilesList();
  renderLensesAndBricks(st);
  renderThreads(st);
  renderGuardrails(st);
  renderToolsList(st);
  renderContextRibbon(st);
  renderApprovalsChrome(st);
  renderChatHistory(st);
}

function wireEvents() {
  // Left rail tabs
  $$(".rail-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.rail;
      $$(".rail-tab").forEach((b) => b.classList.toggle("active", b.dataset.rail === target));
      $$(".rail-panel").forEach((p) => p.classList.toggle("active", p.dataset.railPanel === target));
    });
  });

  $("#file-filter")?.addEventListener("input", () => loadFilesList());
  $("#btn-refresh-files")?.addEventListener("click", () => loadFilesList());
  $("#btn-expand-all")?.addEventListener("click", () => {
    const tree = buildFileTree(cachedFiles, new Map());
    for (const d of collectAllDirPaths(tree)) expandedDirs.add(d);
    renderFilesList();
  });
  $("#btn-collapse-all")?.addEventListener("click", () => {
    expandedDirs.clear();
    renderFilesList();
  });
  sdk.ui.onLocal("open_file", ({ path }) => {
    if (path && path !== activeFilePath) {
      activeFilePath = path;
      expandAncestors(path);
      renderFilesList();
    }
  });

  $("#lens-select")?.addEventListener("change", async (ev) => {
    await sdk.lenses.activate(ev.target.value);
    await sdk.refreshState();
  });

  $("#skin-select")?.addEventListener("change", async (ev) => {
    await sdk.skins.switchTo(ev.target.value);
    await sdk.refreshState();
  });

  const dpoSlider = $("#dpo-scale-slider");
  const dpoVal = $("#dpo-scale-val");
  dpoSlider?.addEventListener("input", () => {
    if (dpoVal) dpoVal.textContent = Number(dpoSlider.value).toFixed(2);
  });
  dpoSlider?.addEventListener("change", async () => {
    const val = Number(dpoSlider.value);
    try {
      const res = await sdk.runtime.updateParams({ dpo_scale: val });
      const note = res.runtime_params?.supports_live_dpo_scale ? "live applied" : "stored (baked core · v4 pending)";
      showBreadcrumb(`DPO scale → ${val.toFixed(2)} (${note} · 0 brick invalidation)`);
    } catch (err) {
      showBreadcrumb(`DPO scale error: ${err.message}`);
    }
  });

  $("#btn-sync-kv")?.addEventListener("click", async () => {
    try {
      const res = await sdk.kv.sync();
      showBreadcrumb(`Synced ${res.total_pages} pages (${fmtTokens(res.total_tokens)}t) in ${res.compose_ms}ms`);
    } catch (err) {
      showBreadcrumb(`KV Sync error: ${err.message}`);
    }
  });

  $("#btn-undo")?.addEventListener("click", async () => {
    const res = await sdk.events.undo();
    showBreadcrumb(res.ok ? `Undid: ${res.label}` : res.error);
    await sdk.refreshState();
  });

  $("#btn-fork-thread")?.addEventListener("click", async () => {
    const res = await sdk.chat.fork();
    showBreadcrumb(`Forked shared-VRAM thread: ${res.thread?.title}`);
    await sdk.refreshState();
  });

  $("#btn-new-lens")?.addEventListener("click", async () => {
    const name = window.prompt("New Context Lens name:");
    if (!name) return;
    const id = name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
    const st = sdk.getState();
    await sdk.lenses.save({
      id: id || `lens_${Date.now()}`,
      name,
      mounted_ids: (st?.activeBricks || []).filter((b) => b.tier === "T1").map((b) => b.id),
      hot_id: (st?.activeBricks || []).find((b) => b.tier === "T2")?.id || null,
    });
    await sdk.refreshState();
  });

  $("#btn-add-guard-rule")?.addEventListener("click", async () => {
    const pat = ($("#guard-pattern")?.value || "").trim();
    const mode = $("#guard-mode")?.value || "deny";
    if (!pat) return;
    const g = await sdk.guardrails.get();
    const pol = g.policy || {};
    pol.rules = [...(pol.rules || []), { pattern: pat, mode, reason: "Added via Studio UI" }];
    await sdk.guardrails.update(pol);
    $("#guard-pattern").value = "";
    showBreadcrumb(`Guardrail added: ${pat} → ${mode}`);
    await sdk.refreshState();
    await loadFilesList();
  });

  $("#context-ribbon")?.addEventListener("click", () => {
    sdk.ui.openTab("kv_inspector");
  });

  // Composer submit & @file autocomplete
  const input = $("#chat-input");
  input?.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      sendChatMessage();
    }
  });

  input?.addEventListener("input", () => {
    const val = input.value;
    const m = val.match(/@([a-zA-Z0-9_./-]*)$/);
    const pop = $("#composer-autocomplete");
    if (!m) {
      pop.classList.add("hidden");
      return;
    }
    const q = m[1].toLowerCase();
    const matches = cachedFiles.filter((f) => f.path.toLowerCase().includes(q)).slice(0, 8);
    if (!matches.length) {
      pop.classList.add("hidden");
      return;
    }
    pop.classList.remove("hidden");
    pop.innerHTML = matches
      .map((f) => `<div class="ac-item" data-ac="${esc(f.path)}"><span>@${esc(f.path)}</span><span class="muted-label">${f.est_tokens}t</span></div>`)
      .join("");
    pop.querySelectorAll(".ac-item").forEach((el) => {
      el.addEventListener("click", () => {
        input.value = val.replace(/@([a-zA-Z0-9_./-]*)$/, `@${el.dataset.ac} `);
        pop.classList.add("hidden");
        input.focus();
      });
    });
  });

  $("#btn-send-chat")?.addEventListener("click", () => sendChatMessage());

  sdk.ui.onLocal("webmcp_executed", ({ name, arguments: args }) => {
    showBreadcrumb(`🤖 Agent piloted ${name}(${JSON.stringify(args)})`);
  });

  sdk.onEvent("ttl_evicted", (d) => {
    showBreadcrumb(`TTL auto-paged ${(d.evicted_ids || []).length} ephemeral T3 brick(s) to Vault`);
  });
}

async function boot() {
  wireEvents();
  sdk.subscribe(renderShell);
  sdk.connectEvents();
  await sdk.refreshState();
  await loadFilesList();
}

boot().catch((err) => console.error("[KVLink Studio] boot error:", err));

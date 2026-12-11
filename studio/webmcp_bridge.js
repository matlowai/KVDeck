/**
 * Wave 3 — Unified `comfyui-snap`-Style Native Browser WebMCP Mirror & Companion KB UI
 *
 * Mirrors KVDeck Studio's canonical tool table directly onto native browser WebMCP
 * (`document.modelContext ?? navigator.modelContext`) with:
 *   - Top-level `window.isSecureContext` guard
 *   - Clean `AbortController` registration lifecycle (zero stale duplicate tools)
 *   - Annotations (`readOnlyHint`, `consequentialHint`, `untrustedContentHint`)
 *   - Self-correcting `checkArgs(schema, args)` returning LLM-actionable repair hints
 *   - Universal `if_revision` + `propose` + `dry_run` preview contract
 *   - Dual `dataUrls` <-> MCP `image` content block translation
 *   - Live WebMCP Status Pill + Chrome Flag Guide (`chrome://flags/#enable-webmcp-testing`)
 *   - Companion KB zero-VRAM search (`<form tool-name="kvlink_kb_search">`) +
 *     1-click `canon:docs_md:v1` read-only `.kvb3` brick pin hook!
 */

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** Self-correcting schema validator (ported from comfyui-snap tools.js pattern). */
export function checkArgs(schema, args) {
  const obj = args == null ? {} : args;
  if (typeof obj !== "object" || Array.isArray(obj)) {
    return {
      ok: false,
      error: "arguments must be a plain JSON object",
      hint: "Provide an object matching inputSchema.properties.",
    };
  }
  const props = (schema && schema.properties) || {};
  const required = (schema && Array.isArray(schema.required) ? schema.required : []) || [];
  const missing = required.filter((k) => obj[k] === undefined || obj[k] === null || obj[k] === "");
  if (missing.length) {
    return {
      ok: false,
      error: `Missing required argument(s): ${missing.join(", ")}`,
      missing,
      hint: `Supply non-empty values for: ${missing.join(", ")}.`,
    };
  }
  const typeErrors = [];
  for (const [k, v] of Object.entries(obj)) {
    if (!(k in props) || v === undefined || v === null) continue;
    const spec = props[k];
    if (spec.type === "string" && typeof v !== "string") {
      typeErrors.push(`'${k}' must be string (got ${typeof v})`);
    } else if (spec.type === "integer" && (!Number.isInteger(v))) {
      typeErrors.push(`'${k}' must be integer`);
    } else if (spec.type === "boolean" && typeof v !== "boolean") {
      typeErrors.push(`'${k}' must be boolean`);
    }
    if (Array.isArray(spec.enum) && !spec.enum.includes(v)) {
      typeErrors.push(`'${k}' must be one of [${spec.enum.join(", ")}]`);
    }
  }
  if (typeErrors.length) {
    return {
      ok: false,
      error: typeErrors.join("; "),
      typeErrors,
      hint: "Correct the parameter types/enums and retry.",
    };
  }
  return { ok: true };
}

/** Dual `dataUrls` <-> MCP `image` content block translation. */
export function normalizeToolResultForMCP(payload) {
  if (payload && typeof payload === "object" && !Array.isArray(payload)) {
    const { dataUrls, ...rest } = payload;
    const content = [{ type: "text", text: JSON.stringify(rest) }];
    if (Array.isArray(dataUrls)) {
      for (const u of dataUrls.slice(0, 6)) {
        if (typeof u === "string" && u.startsWith("data:") && u.includes(";base64,")) {
          const [hdr, b64] = u.split(";base64,", 2);
          content.push({ type: "image", mimeType: hdr.slice(5) || "image/png", data: b64 });
        }
      }
    }
    return { content, structuredContent: rest };
  }
  return { content: [{ type: "text", text: JSON.stringify(payload) }] };
}

export function getNativeModelContext() {
  if (typeof window === "undefined" || !window.isSecureContext) return null;
  const mc = (typeof document !== "undefined" && document.modelContext) || (typeof navigator !== "undefined" && navigator.modelContext) || null;
  if (mc && typeof mc.registerTool === "function") return mc;
  return null;
}

export function initWebMCPAndCompanionKB({
  sdk,
  announceLive,
  showBreadcrumb,
  syncOverlayInert,
  trapFocusInModal,
  getState,
  voiceWizardCtrl,
}) {
  const $ = (sel) => document.querySelector(sel);
  let abortCtrl = null;
  let mirroredNames = [];
  let guidePrevFocus = null;
  let kbPinnedReceipt = null;

  function buildUnifiedTools() {
    return [
      {
        name: "kvlink_kb_search",
        description: "Zero-VRAM SQLite FTS5 search over KVDeck Studio Companion KB (shortcuts, WCAG 2.2 AA, Chrome WebMCP flag, 7 Thought Arcs).",
        inputSchema: {
          type: "object",
          properties: {
            query: { type: "string", description: "Search query for Companion KB." },
            top_k: { type: "integer", description: "Max hits (1-20)." },
          },
          required: ["query"],
        },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute(args) {
          const check = checkArgs(this.inputSchema, args);
          if (!check.ok) return normalizeToolResultForMCP(check);
          const res = await sdk.kb.search(args.query, args.top_k || 6);
          return normalizeToolResultForMCP(res);
        },
      },
      {
        name: "kvlink_describe_view",
        description: "Return the blind-friendly canonical semantic summary of the current KVDeck Studio view.",
        inputSchema: { type: "object", properties: {} },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute() {
          const pkt = voiceWizardCtrl ? voiceWizardCtrl.describeCurrentView() : { summary: "KVDeck Studio active." };
          return normalizeToolResultForMCP({ ok: true, packet: pkt });
        },
      },
      {
        name: "kvlink_list_bricks",
        description: "Inspect active mounted GPU KV bricks, token count, and busRevision.",
        inputSchema: { type: "object", properties: {} },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute() {
          const st = (typeof getState === "function" ? getState() : null) || {};
          return normalizeToolResultForMCP({
            ok: true,
            busRevision: st.busRevision || 1,
            activeBricks: (st.activeBricks || []).map((b) => ({
              id: b.id,
              file: b.file,
              tier: b.tier,
              tokens: b.tokens,
            })),
          });
        },
      },
      {
        name: "kvlink_propose_mount",
        description: "Propose or dry-run mounting a workspace file onto the GPU KV bus with optimistic if_revision check.",
        inputSchema: {
          type: "object",
          properties: {
            path: { type: "string", description: "Workspace-relative path." },
            tier: { type: "string", enum: ["T1", "T2"], description: "KV tier." },
            if_revision: { type: "integer", description: "Expected busRevision." },
            propose: { type: "boolean", description: "True to preview without mutating." },
            dry_run: { type: "boolean", description: "True for dry-run only." },
          },
          required: ["path"],
        },
        annotations: { readOnlyHint: false, consequentialHint: true, untrustedContentHint: false },
        async execute(args) {
          const check = checkArgs(this.inputSchema, args);
          if (!check.ok) return normalizeToolResultForMCP(check);
          const st = (typeof getState === "function" ? getState() : null) || {};
          const curRev = Number(st.busRevision || 1);
          if (args.if_revision !== undefined && Number(args.if_revision) !== curRev) {
            return normalizeToolResultForMCP({
              ok: false,
              code: "REVISION_CONFLICT",
              expected: args.if_revision,
              current: curRev,
            });
          }
          if (args.propose !== false || args.dry_run) {
            return normalizeToolResultForMCP({
              ok: true,
              proposal_only: true,
              dry_run: Boolean(args.dry_run),
              path: args.path,
              tier: args.tier || "T1",
              busRevision: curRev,
            });
          }
          const res = await sdk.kv.mountFile(args.path, args.tier || "T1");
          return normalizeToolResultForMCP({ ok: true, mounted: res });
        },
      },
      {
        name: "kvlink_ui_glow",
        description: "Make one or more KVDeck Studio UI widgets glow with numbered callout tags (e.g. studio.context_ribbon, studio.perf_meter, studio.loop_oscilloscope, studio.context_mode).",
        inputSchema: {
          type: "object",
          properties: {
            targets: { type: "array", items: { type: "string" }, description: "List of studio.* data-target IDs to glow." },
            note: { type: "string", description: "Short plain-English callout note." },
          },
          required: ["targets"],
        },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute(args) {
          const lit = window.KVLinkTutorials?.glow ? window.KVLinkTutorials.glow(args?.targets || [], { note: args?.note || "" }) : [];
          return normalizeToolResultForMCP({ ok: true, highlighted: lit });
        },
      },
      {
        name: "kvlink_ui_helper_ask",
        description: "Ask the built-in Studio Helper Agent to explain a concept, highlight widgets, or stage an interactive Penguin tutorial scene.",
        inputSchema: {
          type: "object",
          properties: {
            question: { type: "string", description: "User question or UI instruction." },
          },
          required: ["question"],
        },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute(args) {
          const check = checkArgs(this.inputSchema, args);
          if (!check.ok) return normalizeToolResultForMCP(check);
          const res = await sdk.tutorials.askHelper(args.question, { useLlm: false });
          if (window.KVLinkTutorials?.executeActions && Array.isArray(res.actions)) {
            await window.KVLinkTutorials.executeActions(res.actions);
          }
          return normalizeToolResultForMCP(res);
        },
      },
    ];
  }

  function mirrorToNativeWebMCP() {
    if (abortCtrl) {
      try {
        abortCtrl.abort();
      } catch {
        // ignore
      }
      abortCtrl = null;
    }
    mirroredNames = [];
    const mc = getNativeModelContext();
    const tools = buildUnifiedTools();
    if (!mc) {
      renderWebMCPStatusCard();
      return { nativeActive: false, mirroredCount: 0, tools: tools.map((t) => t.name) };
    }

    abortCtrl = new AbortController();
    for (const t of tools) {
      try {
        mc.registerTool(
          {
            name: t.name,
            description: t.description,
            inputSchema: t.inputSchema,
            annotations: t.annotations,
            execute: (input) => t.execute(input),
          },
          { signal: abortCtrl.signal }
        );
        mirroredNames.push(t.name);
      } catch (err) {
        console.warn(`[KVDeck WebMCP] registerTool(${t.name}) skipped:`, err);
      }
    }
    renderWebMCPStatusCard();
    return { nativeActive: true, mirroredCount: mirroredNames.length, tools: [...mirroredNames] };
  }

  function renderWebMCPStatusCard() {
    const host = $("#webmcp-bridge-card");
    if (!host) return;
    const mc = getNativeModelContext();
    const secure = Boolean(typeof window !== "undefined" && window.isSecureContext);
    const pill = $("#webmcp-status-pill");
    if (pill) {
      if (mc) {
        pill.className = "badge badge-emerald";
        pill.textContent = `● Native WebMCP (${mirroredNames.length} tools)`;
      } else {
        pill.className = "badge";
        pill.textContent = secure ? "○ Local Bridge (Flag Off)" : "○ Insecure Context";
      }
    }
    const pinBadge = $("#kb-pin-status");
    if (pinBadge && kbPinnedReceipt) {
      pinBadge.textContent = `Pinned: ${kbPinnedReceipt.primer_id} (${kbPinnedReceipt.estimated_tokens}t · 0 B SSD wear)`;
    }
  }

  async function runKbSearch(query) {
    const out = $("#kb-search-results");
    if (!out) return;
    const q = String(query || "").trim();
    if (!q) {
      out.innerHTML = `<div class="muted-label">Enter a topic (e.g. <code>webmcp</code>, <code>Alt+D</code>, <code>64k</code>, <code>Thought Arcs</code>).</div>`;
      return;
    }
    out.innerHTML = `<div class="muted-label">Searching Companion KB…</div>`;
    try {
      const res = await sdk.kb.search(q, 5);
      const hits = Array.isArray(res.hits) ? res.hits : [];
      if (!hits.length) {
        out.innerHTML = `<div class="muted-label">No Companion KB matches for "${esc(q)}".</div>`;
        return;
      }
      out.innerHTML = hits
        .map(
          (h) => `
            <div class="kb-hit-card">
              <div class="kb-hit-title">${esc(h.heading)}</div>
              <div class="kb-hit-snippet">${esc(h.snippet)}</div>
            </div>
          `
        )
        .join("");
      announceLive(`Companion KB found ${hits.length} section${hits.length === 1 ? "" : "s"} for ${q}.`);
    } catch (err) {
      out.innerHTML = `<div class="muted-label">KB search error: ${esc(err.message)}</div>`;
    }
  }

  async function pinCompanionKbBrick() {
    const badge = $("#kb-pin-status");
    if (badge) badge.textContent = "Pinning canon:docs_md:v1 brick…";
    try {
      const res = await sdk.kb.pinBrick();
      kbPinnedReceipt = res;
      if (badge) {
        badge.textContent = `Pinned: ${res.primer_id} (${res.estimated_tokens}t · 0 B SSD wear)`;
      }
      showBreadcrumb(`Pinned Companion KB (${res.primer_id} · ${res.estimated_tokens}t)`);
      announceLive(`Pinned read-only Companion KB brick ${res.primer_id} with zero SSD wear.`);
      return res;
    } catch (err) {
      if (badge) badge.textContent = `Pin failed: ${err.message}`;
      return null;
    }
  }

  async function openWebMCPGuide() {
    const ov = $("#webmcp-guide-overlay");
    if (!ov) return;
    guidePrevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    ov.classList.remove("hidden");
    syncOverlayInert();
    $("#btn-close-webmcp-guide")?.focus();
    const body = $("#webmcp-guide-body");
    if (body) {
      try {
        const g = await sdk.kb.webmcpGuide();
        const sec = g.section || {};
        body.innerHTML = `
          <p><strong>Flag URL:</strong> <code>${esc(g.flag_url || "chrome://flags/#enable-webmcp-testing")}</code></p>
          <p><strong>Native API:</strong> <code>${esc(g.api_surface || "document.modelContext ?? navigator.modelContext")}</code> (Secure Context: <code>${esc(String(window.isSecureContext))}</code>)</p>
          <p><strong>Local MCP Endpoint:</strong> <code>POST /api/studio/mcp</code> (<code>kvlink-kb-mcp</code> read-only default; opt-in <code>kvlink-workspace-mcp</code>)</p>
          <pre tabindex="0"><code>${esc(sec.body || "Enable chrome://flags/#enable-webmcp-testing and relaunch Chrome.")}</code></pre>
        `;
      } catch (err) {
        body.textContent = `Could not load guide: ${err.message}`;
      }
    }
    announceLive("Chrome WebMCP setup guide opened.");
  }

  function closeWebMCPGuide() {
    const ov = $("#webmcp-guide-overlay");
    if (!ov || ov.classList.contains("hidden")) return;
    ov.classList.add("hidden");
    syncOverlayInert();
    if (guidePrevFocus && typeof guidePrevFocus.focus === "function") {
      guidePrevFocus.focus();
    }
    guidePrevFocus = null;
  }

  // Wire UI elements inside MCP Left Rail Tab + Guide Modal
  $("#kb-search-form")?.addEventListener("submit", (ev) => {
    ev.preventDefault();
    runKbSearch($("#kb-search-input")?.value || "");
  });
  $("#btn-pin-kb-brick")?.addEventListener("click", () => pinCompanionKbBrick());
  $("#btn-open-webmcp-guide")?.addEventListener("click", () => openWebMCPGuide());
  $("#btn-close-webmcp-guide")?.addEventListener("click", () => closeWebMCPGuide());
  $("#btn-webmcp-guide-done")?.addEventListener("click", () => closeWebMCPGuide());
  $("#webmcp-guide-overlay")?.addEventListener("click", (ev) => {
    if (ev.target === $("#webmcp-guide-overlay")) closeWebMCPGuide();
  });
  $("#webmcp-guide-overlay")?.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeWebMCPGuide();
    } else {
      trapFocusInModal($("#webmcp-guide-overlay"), ev);
    }
  });

  const mirrorInfo = mirrorToNativeWebMCP();

  const api = {
    mirrorToNativeWebMCP,
    runKbSearch,
    pinCompanionKbBrick,
    openWebMCPGuide,
    closeWebMCPGuide,
    checkArgs,
    normalizeToolResultForMCP,
    getStatus: () => ({
      isSecureContext: Boolean(typeof window !== "undefined" && window.isSecureContext),
      nativeActive: Boolean(getNativeModelContext()),
      mirroredTools: [...mirroredNames],
      kbPinnedReceipt,
      initialMirror: mirrorInfo,
    }),
    destroy: () => {
      if (abortCtrl) abortCtrl.abort();
      abortCtrl = null;
    },
  };

  if (typeof window !== "undefined") {
    window.KVLinkWebMCPBridge = api;
  }
  return api;
}

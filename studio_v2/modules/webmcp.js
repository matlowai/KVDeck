/**
 * KVDeck Studio v2 — Always-Active WebMCP Bridge & Companion KB / Seam Packs Surface
 *
 * Mirrors canonical `kvlink_*` + active workspace skin (`book.*`, `craft.*`, `graph.*`,
 * `ui.*`, `kv.*`) tools onto native `document.modelContext ?? navigator.modelContext`.
 */
import { createCockpitTools } from "./cockpit_tools.js";
import { api } from "./api_client.js";
import { escapeHtml, showToast } from "./utils.js";

/** Self-correcting JSON-schema argument validator returning LLM-actionable hints. */
export function checkArgs(schema, args) {
  const obj = args == null ? {} : args;
  if (typeof obj !== "object" || Array.isArray(obj)) {
    return { ok: false, error: "arguments must be a plain JSON object", hint: "Provide a JSON object." };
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
    if (spec.type === "string" && typeof v !== "string") typeErrors.push(`'${k}' must be string`);
    else if (spec.type === "integer" && !Number.isInteger(v)) typeErrors.push(`'${k}' must be integer`);
    else if (spec.type === "boolean" && typeof v !== "boolean") typeErrors.push(`'${k}' must be boolean`);
    if (Array.isArray(spec.enum) && !spec.enum.includes(v)) {
      typeErrors.push(`'${k}' must be one of [${spec.enum.join(", ")}]`);
    }
  }
  if (typeErrors.length) {
    return { ok: false, error: typeErrors.join("; "), typeErrors, hint: "Fix parameter types/enums and retry." };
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
  const mc =
    (typeof document !== "undefined" && document.modelContext) ||
    (typeof navigator !== "undefined" && navigator.modelContext) ||
    null;
  return mc && typeof mc.registerTool === "function" ? mc : null;
}

/** Summarize auto / confirm / deny policy counts using canonical `webmcp_policy` first. */
export function computeWebMCPPolicyCounts(tools = [], guardrailPolicy = null) {
  const rawPol = guardrailPolicy?.webmcp_policy || guardrailPolicy?.webmcp_policies || guardrailPolicy?.tool_policies || null;
  const toolPolicies = rawPol && typeof rawPol === "object" ? rawPol : {};
  const hasExplicitMap = Boolean(rawPol && typeof rawPol === "object" && Object.keys(rawPol).length > 0);
  let auto = 0;
  let confirm = 0;
  let deny = 0;
  for (const t of tools) {
    const explicit = String(toolPolicies[t.name] || toolPolicies.default_mode || "").toLowerCase();
    if (explicit === "deny") deny += 1;
    else if (explicit === "confirm") confirm += 1;
    else if (explicit === "auto") auto += 1;
    else {
      const risk = String(t.risk || (t.annotations?.readOnlyHint ? "read_ui" : "mutate")).toLowerCase();
      if (risk.includes("deny") || risk.includes("block")) deny += 1;
      else if (risk.includes("confirm") || risk.includes("mutate") || t.annotations?.consequentialHint) confirm += 1;
      else auto += 1;
    }
  }
  return {
    total: tools.length,
    auto,
    confirm,
    deny,
    evaluatedByServer: hasExplicitMap,
    label: hasExplicitMap ? "Workspace policy" : "Declared tool risks",
  };
}

export function createWebMCPController({ state, cockpit, onOpenWorkspace, onDescribeView, onRefreshLight } = {}) {
  const $ = (id) => document.getElementById(id);
  let abortCtrl = null;
  let mirroredNames = [];
  let skinTools = [];
  let kbPinnedReceipt = null;
  let cachedSkills = null;
  let cachedMcpServers = null;
  let cachedGuardrails = null;
  let packsReadError = null;

  const core = createCockpitTools({ cockpit, normalize: normalizeToolResultForMCP });
  function buildCanonicalTools() {
    return [
      ...core.descriptors(),
      {
        name: "kvlink_kb_search",
        description: "Zero-VRAM SQLite FTS5 search over KVDeck Companion KB.",
        risk: "read_ui",
        inputSchema: {
          type: "object",
          properties: { query: { type: "string" }, top_k: { type: "integer" } },
          required: ["query"],
        },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute(args) {
          const check = checkArgs(this.inputSchema, args);
          if (!check.ok) return normalizeToolResultForMCP(check);
          return normalizeToolResultForMCP(await api.kbSearch(args.query, args.top_k || 6));
        },
      },
      {
        name: "kvlink_describe_view",
        description: "Return blind-friendly canonical semantic summary of the active KVDeck Studio v2 view.",
        risk: "read_ui",
        inputSchema: { type: "object", properties: {} },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute() {
          const pkt = onDescribeView?.() || { door: state.activeDoor, summary: "KVDeck Studio v2 active." };
          return normalizeToolResultForMCP({ ok: true, packet: pkt });
        },
      },
      {
        name: "kvlink_list_bricks",
        description: "Inspect active mounted KV bricks, token count, and busRevision.",
        risk: "read_ui",
        inputSchema: { type: "object", properties: {} },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute() {
          const st = state.studioState || {};
          return normalizeToolResultForMCP({
            ok: true,
            busRevision: st.busRevision ?? 1,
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
        description: "Propose or mount a workspace file onto KV-as-RAM with optimistic if_revision guard.",
        risk: "mutate",
        inputSchema: {
          type: "object",
          properties: {
            path: { type: "string" },
            tier: { type: "string", enum: ["T1", "T2"] },
            if_revision: { type: "integer" },
            propose: { type: "boolean" },
            dry_run: { type: "boolean" },
          },
          required: ["path"],
        },
        annotations: { readOnlyHint: false, consequentialHint: true, untrustedContentHint: false },
        async execute(args) {
          const check = checkArgs(this.inputSchema, args);
          if (!check.ok) return normalizeToolResultForMCP(check);
          const curRev = Number(state.studioState?.busRevision ?? 1);
          if (args.if_revision !== undefined && Number(args.if_revision) !== curRev) {
            return normalizeToolResultForMCP({ ok: false, code: "REVISION_CONFLICT", current: curRev });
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
          const res = await api.mountFile(args.path, args.tier || "T1");
          await onRefreshLight?.();
          return normalizeToolResultForMCP({ ok: true, mounted: res });
        },
      },
      {
        name: "kvlink_switch_workspace",
        description: "Open a KVDeck workspace skin (chronicler, code_ide, graph_explorer, spatial_lens).",
        risk: "read_ui",
        inputSchema: {
          type: "object",
          properties: {
            workspace: { type: "string", enum: ["chronicler", "code_ide", "graph_explorer", "spatial_lens"] },
          },
          required: ["workspace"],
        },
        annotations: { readOnlyHint: true, consequentialHint: false, untrustedContentHint: false },
        async execute(args) {
          const check = checkArgs(this.inputSchema, args);
          if (!check.ok) return normalizeToolResultForMCP(check);
          await onOpenWorkspace?.(args.workspace);
          return normalizeToolResultForMCP({ ok: true, workspace: args.workspace });
        },
      },
    ];
  }

  function getAllTools() {
    const mappedSkin = skinTools.filter(t => !t.name.startsWith("cockpit.")).map((t) => ({
      name: t.name,
      description: t.description || `Workspace skin tool (${t.skinId})`,
      risk: t.risk || "read_ui",
      skinId: t.skinId,
      inputSchema: t.inputSchema || { type: "object", properties: {} },
      annotations: { readOnlyHint: String(t.risk || "read_ui").startsWith("read"), consequentialHint: !String(t.risk || "read_ui").startsWith("read"), untrustedContentHint: false },
      async execute(args) {
        const check = checkArgs(this.inputSchema, args);
        return normalizeToolResultForMCP(check.ok ? await t.handler(args || {}) : check);
      },
    }));
    return [...buildCanonicalTools(), ...mappedSkin];
  }

  function mirrorToNativeWebMCP() {
    if (abortCtrl) { try { abortCtrl.abort(); } catch { /* ignore */ } abortCtrl = null; }
    mirroredNames = [];
    const allTools = getAllTools();
    const mc = getNativeModelContext();
    if (!mc) {
      renderToolsDoor();
      return { nativeActive: false, mirroredCount: 0, tools: allTools.map((t) => t.name) };
    }
    abortCtrl = new AbortController();
    for (const t of allTools) {
      try {
        mc.registerTool({ name: t.name, description: t.description, inputSchema: t.inputSchema, annotations: t.annotations, execute: (input) => t.execute(input) }, { signal: abortCtrl.signal });
        mirroredNames.push(t.name);
      } catch { /* skip unsupported duplicate */ }
    }
    renderToolsDoor();
    return { nativeActive: true, mirroredCount: mirroredNames.length, tools: [...mirroredNames] };
  }

  function setSkinTools(nextSkinTools = []) {
    skinTools = Array.isArray(nextSkinTools) ? nextSkinTools : [];
    return mirrorToNativeWebMCP();
  }

  async function refreshPacksAndStatus() {
    packsReadError = null;
    const errs = [];
    const [skillsRes, mcpRes, guardRes] = await Promise.all([
      api.getSkills().catch((e) => { errs.push(`skills: ${e.message}`); return null; }),
      api.getMcpServers().catch((e) => { errs.push(`mcp: ${e.message}`); return null; }),
      api.getGuardrails().catch((e) => { errs.push(`guardrails: ${e.message}`); return null; }),
    ]);
    cachedSkills = Array.isArray(skillsRes?.skills) ? skillsRes.skills : null;
    cachedMcpServers = Array.isArray(mcpRes?.servers) ? mcpRes.servers : null;
    cachedGuardrails = guardRes?.policy || guardRes || null;
    if (errs.length) packsReadError = errs.join("; ");
    renderToolsDoor();
  }

  function renderToolsDoor() {
    const statusPill = $("v2-webmcp-status-pill");
    const countsEl = $("v2-webmcp-counts");
    const listEl = $("v2-webmcp-tool-list");
    const packsEl = $("v2-seam-packs-grid");
    const pinBadge = $("v2-kb-pin-status");

    const allTools = getAllTools();
    const counts = computeWebMCPPolicyCounts(allTools, cachedGuardrails);
    const mc = getNativeModelContext();
    const secure = Boolean(typeof window !== "undefined" && window.isSecureContext);

    if (statusPill) {
      statusPill.className = mc ? "pill pill-emerald" : "pill";
      statusPill.textContent = mc
        ? `Native WebMCP Live · ${mirroredNames.length} tools`
        : secure
          ? `Local Bridge Ready (${allTools.length} tools · Chrome flag off)`
          : `Local Bridge (${allTools.length} tools · non-HTTPS context)`;
    }
    if (countsEl) {
      const scopeTag = counts.evaluatedByServer ? "Policy" : "Declared tool risks";
      countsEl.innerHTML =
        `<span class="pill pill-mono">${escapeHtml(scopeTag)}</span>` +
        `<span class="pill pill-emerald">auto: ${counts.auto}</span>` +
        `<span class="pill pill-amber">confirm: ${counts.confirm}</span>` +
        `<span class="pill">deny: ${counts.deny}</span>`;
    }
    if (listEl) {
      listEl.innerHTML = allTools
        .map(
          (t) =>
            `<div class="fact-row"><div><span class="fact-key mono">${escapeHtml(t.name)}</span><div class="muted-xs">${escapeHtml(t.description)}</div></div><span class="pill pill-mono">${escapeHtml(t.skinId || "canonical")} · ${escapeHtml(t.risk || "read_ui")}</span></div>`,
        )
        .join("");
    }
    if (pinBadge && kbPinnedReceipt) {
      pinBadge.textContent = `Pinned: ${kbPinnedReceipt.primer_id || "canon:docs_md:v1"} (${kbPinnedReceipt.estimated_tokens || 0}t · 0 B SSD wear)`;
    }
    if (packsEl) {
      if (cachedSkills === null && cachedMcpServers === null) {
        packsEl.innerHTML = `<div class="muted-xs">${packsReadError ? `Pack status unavailable (${escapeHtml(packsReadError)})` : "Waiting for workspace pack & MCP connection…"}</div>`;
      } else {
        const packs = [
          ...(cachedSkills || []).map((s) => ({
            name: s.name || s.id || "Seam Pack",
            kind: "kvdeck pack",
            desc: s.description || s.path || "Workspace SKILL.md pack",
            badge: (s.mounted ?? s.loaded) ? "Mounted" : "Available",
          })),
          ...(cachedMcpServers || []).map((m) => ({
            name: m.name || m.id || "MCP Server",
            kind: "MCP Server",
            desc: m.command || m.url || "External MCP server",
            badge: m.connected ? "Connected" : "Idle",
          })),
        ];
        packsEl.innerHTML = packs.length
          ? packs.map((p) => `<div class="brick-item"><div class="brick-head"><span class="brick-title">${escapeHtml(p.name)}</span><span class="pill pill-mono">${escapeHtml(p.badge)}</span></div><div class="muted-xs">${escapeHtml(p.kind)} · ${escapeHtml(p.desc)}</div></div>`).join("")
          : `<div class="muted-xs">Connected · No external Seam Packs or MCP servers registered.</div>`;
      }
    }
  }

  async function runKbSearch(query) {
    const out = $("v2-kb-results");
    const q = String(query || "").trim();
    if (!out) return null;
    if (!q) {
      out.innerHTML = `<div class="muted-xs">Enter a query (e.g. <code>webmcp</code>, <code>64k</code>, <code>Alt+D</code>).</div>`;
      return null;
    }
    out.innerHTML = `<div class="muted-xs">Searching zero-VRAM SQLite FTS5 Companion KB…</div>`;
    try {
      const res = await api.kbSearch(q, 6);
      const hits = Array.isArray(res?.hits) ? res.hits : [];
      out.innerHTML = hits.length
        ? hits
            .map(
              (h) =>
                `<div class="kb-hit-card"><div class="kb-hit-title">${escapeHtml(h.heading || h.slug || "Result")}</div><div class="kb-hit-snippet">${escapeHtml(h.snippet || "")}</div></div>`,
            )
            .join("")
        : `<div class="muted-xs">No Companion KB matches for "${escapeHtml(q)}".</div>`;
      return res;
    } catch (err) {
      out.innerHTML = `<div class="muted-xs">KB search error: ${escapeHtml(err.message)}</div>`;
      return null;
    }
  }

  async function pinCompanionKbBrick() {
    const badge = $("v2-kb-pin-status");
    if (badge) badge.textContent = "Pinning canon:docs_md:v1…";
    try {
      const res = await api.kbPinBrick();
      kbPinnedReceipt = res;
      renderToolsDoor();
      showToast(`Pinned ${res.primer_id || "canon:docs_md:v1"} (${res.estimated_tokens || 0}t · 0 B SSD wear)`);
      return res;
    } catch (err) {
      if (badge) badge.textContent = `Pin failed: ${err.message}`;
      showToast(`KB pin failed: ${err.message}`, true);
      return null;
    }
  }

  function wire() {
    $("v2-kb-search-form")?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      runKbSearch($("v2-kb-search-input")?.value || "");
    });
    $("btn-v2-pin-kb")?.addEventListener("click", () => pinCompanionKbBrick());
    $("btn-v2-webmcp-refresh")?.addEventListener("click", () => {
      mirrorToNativeWebMCP();
      refreshPacksAndStatus();
      showToast("WebMCP tools & Seam Packs refreshed");
    });
    $("btn-v2-copy-chrome-flag")?.addEventListener("click", async () => {
      const flag = "chrome://flags/#enable-webmcp-testing";
      try {
        await navigator.clipboard?.writeText(flag);
        showToast(`Copied ${flag}`);
      } catch {
        showToast(flag);
      }
    });
  }

  const initialMirror = mirrorToNativeWebMCP();
  const controller = {
    mirrorToNativeWebMCP,
    loadCockpit: () => core.load().then(mirrorToNativeWebMCP),
    dispatchCockpit: core.dispatch,
    setSkinTools,
    refreshPacksAndStatus,
    renderToolsDoor,
    runKbSearch,
    pinCompanionKbBrick,
    wire,
    getAllToolDescriptors: () => getAllTools(),
    getStatus: () => ({
      isSecureContext: Boolean(typeof window !== "undefined" && window.isSecureContext),
      nativeActive: Boolean(getNativeModelContext()),
      mirroredTools: [...mirroredNames],
      allTools: getAllTools().map((t) => t.name),
      policyCounts: computeWebMCPPolicyCounts(getAllTools(), cachedGuardrails),
      kbPinnedReceipt,
      initialMirror,
    }),
    destroy: () => {
      if (abortCtrl) abortCtrl.abort();
      abortCtrl = null;
    },
  };
  if (typeof window !== "undefined") window.KVDeckV2WebMCP = controller;
  return controller;
}

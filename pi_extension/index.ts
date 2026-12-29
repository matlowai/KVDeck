import { type ExtensionAPI, type ExtensionContext, isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { StringEnum } from "@earendil-works/pi-ai";
import { Type } from "typebox";

const KVDECKD_URL = (process.env.KVDECKD_URL || "http://127.0.0.1:18740").replace(/\/+$/, "");
const DEFAULT_CONTEXT_WINDOW = 1_048_576;
const DEFAULT_MAX_TOKENS = 262_144;
const MIN_THINKING_MAX_TOKENS = 65_536;
const CHECK_SECONDS = 270; // Node's fetch gives up after 300 without a word, and the daemon's own message is to come before that
const ANSWER_TIMEOUT_MS = 600_000; // a model that thinks answers in one piece; the daemon itself waits as long
const STATUS_KEY = "kvdeck";
const CHECK_WIDGET_KEY = "kvdeck-check";
const ORACLE_TEMPLATES = ["prove_or_refute", "hypothesis_drop", "adversarial_cheater"] as const;
const T0_SECTION_KEYS = ["preamble", "tools", "rules", "skills"] as const;
const VOLATILE_SECTION_KEYS = ["project_context", "docs", "cwd"] as const;

type KVDeckStatus = {
  ok: boolean; tier: string; joins_stored_files?: boolean; soul: string; model: string; core_sha256: string; core_sha256_short?: string;
  mounted_bricks: string[]; ast_skips: number; ast_refreshes: number; context_fill_pct: number;
  status_line: string; alert_level?: "GREEN" | "YELLOW" | "RED" | string; available_souls?: string[];
  backend_kind?: string; universal_tier0?: boolean; last_check_verdict?: string | null;
  last_check_findings_count?: number; last_loop_rescue?: Record<string, unknown> | null;
};
type HttpTagged<T> = T & { _httpStatus?: number; error?: string };
type FlareExtraBody = { kvlink_view_id?: string; brick_ids?: string[]; compose_mode?: string; max_tokens?: number };
type MemoResult = { exit_code: number; text: string; is_error: boolean; footprint_files?: string[]; cache_key?: string };
type PrepareResp = { ok: boolean; system_prompt?: string; structured_sections_mode?: boolean; kvdeck_sections?: Record<string, string> | null; notices?: string[]; added?: { index: number; text: string }[]; flare_extra_body?: FlareExtraBody; status?: KVDeckStatus };
type ToolBeforeResp = { ok: boolean; handled: boolean; result?: MemoResult; status?: KVDeckStatus };
type ToolAfterResp = { ok: boolean; declarative_notice?: string | null; status?: KVDeckStatus };
type CompactResp = { ok: boolean; summary: string; core_sha256: string; status?: KVDeckStatus };
type SoulResp = { ok: boolean; soul?: string; old_soul_id?: string; new_soul_id?: string; core_sha256?: string; history_preserved?: boolean; available?: string[]; available_souls?: string[]; status?: KVDeckStatus; error?: string };
type OracleResp = { ok: boolean; answer?: string; error?: string; max_tokens?: number; dossier?: { est_tokens?: number }; status?: KVDeckStatus };
type BeamSaveResp = { ok: boolean; pattern?: { pattern_id: string; label: string; file_count: number; elapsed_ms: number }; status?: KVDeckStatus; error?: string };
type BeamRestoreResp = { ok: boolean; pattern_id?: string; label?: string; restored_files?: string[]; removed_files?: string[]; left_files?: string[]; note?: string; scar_recorded?: boolean; status?: KVDeckStatus; error?: string };
type BridgeResp = { ok: boolean; alert_level?: string; hud_line?: string; status?: KVDeckStatus; error?: string };
type HandoffResp = { ok: boolean; stardate?: string; markdown?: string; status?: KVDeckStatus; error?: string };
type CheckFinding = { severity: string; line_or_key: string; issue: string; fix: string };
type CheckResp = {
  ok: boolean; verdict?: "PASS" | "WARN" | "FAIL" | string; findings?: CheckFinding[]; findings_count?: number;
  source?: string; clean_room_verified?: boolean; writer_reasoning_stripped?: boolean; artifact_label?: string;
  summary?: string; status?: KVDeckStatus; error?: string;
};
type CanaryResp = { ok: boolean; status?: string; badge?: string; backend_kind?: string; backend_tier?: string; failed_checks?: string[]; error?: string };

function makeSignal(parent?: AbortSignal, timeoutMs = 4000): AbortSignal {
  const timer = AbortSignal.timeout(timeoutMs);
  if (!parent) return timer;
  return typeof AbortSignal.any === "function" ? AbortSignal.any([parent, timer]) : parent;
}

async function kvRequest<T>(method: "GET" | "POST", path: string, body?: Record<string, unknown>, signal?: AbortSignal, timeoutMs = 4000): Promise<HttpTagged<T> | null> {
  try {
    const resp = await fetch(`${KVDECKD_URL}${path}`, {
      method,
      headers: method === "POST" ? { "Content-Type": "application/json" } : undefined,
      body: method === "POST" ? JSON.stringify(body ?? {}) : undefined,
      signal: makeSignal(signal, timeoutMs),
    });
    if (resp.ok) return { ...((await resp.json()) as Record<string, unknown>), _httpStatus: resp.status } as HttpTagged<T>;
    if (resp.status >= 400 && resp.status < 500) {
      const raw = await resp.text();
      try { return { ok: false, ...(JSON.parse(raw) as Record<string, unknown>), _httpStatus: resp.status } as unknown as HttpTagged<T>; }
      catch { return { ok: false, error: raw || `HTTP ${resp.status}`, _httpStatus: resp.status } as unknown as HttpTagged<T>; }
    }
    return null;
  } catch { return null; }
}

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((item) => (typeof item === "string" ? item : item && typeof item === "object" && typeof (item as { text?: unknown }).text === "string" ? (item as { text: string }).text : "")).filter(Boolean).join("\n");
}

function extractSystemSections(sections: Record<string, unknown>): { immutable_t0: Record<string, string>; volatile_project: Record<string, string>; t0_text: string } {
  const immutable_t0: Record<string, string> = {};
  const volatile_project: Record<string, string> = {};
  const t0Parts: string[] = [];
  for (const key of T0_SECTION_KEYS) {
    const txt = typeof sections[key] === "string" ? (sections[key] as string) : extractText(sections[key]);
    if (txt) { immutable_t0[key] = txt; t0Parts.push(txt); }
  }
  for (const key of VOLATILE_SECTION_KEYS) {
    const txt = typeof sections[key] === "string" ? (sections[key] as string) : extractText(sections[key]);
    if (txt) volatile_project[key] = txt;
  }
  return { immutable_t0, volatile_project, t0_text: t0Parts.join("\n\n") };
}

function setBadge(ctx: ExtensionContext, status: KVDeckStatus | null | undefined): void {
  if (!ctx.hasUI) return;
  const alert = (status?.alert_level || "GREEN").toUpperCase();
  const checkTag = status?.last_check_verdict ? ` chk:${status.last_check_verdict}` : "";
  const loopTag = status?.last_loop_rescue ? " loop:RESCUE" : "";
  const label = !status || !status.ok
    ? "[KVDeck offline]"
    : `KVDeck[${alert} ${status.joins_stored_files ? status.tier.toUpperCase() : "TEXT"} ${status.soul}@${(status.core_sha256_short || status.core_sha256 || "").slice(0, 8)} ${status.joins_stored_files ? "b" : "files"}:${status.mounted_bricks?.length ?? 0} skip:${status.ast_skips} ctx:${Number(status.context_fill_pct ?? 0).toFixed(1)}%${checkTag}${loopTag}]`;
  try { ctx.ui.setStatus(STATUS_KEY, label); } catch {}
}

function setCheckWidget(ctx: ExtensionContext, resp: CheckResp): void {
  if (!ctx.hasUI) return;
  const verdict = String(resp.verdict || "FAIL").toUpperCase();
  const findings = Array.isArray(resp.findings) ? resp.findings : [];
  const lines = [
    `KVDeck /check [${verdict}] ${resp.artifact_label || "diff"} (${findings.length} finding(s), clean_room=${Boolean(resp.clean_room_verified)})`,
    ...findings.slice(0, 3).map((f) => `  [${f.severity}] ${f.line_or_key}: ${f.issue}`),
  ];
  try { (ctx.ui as unknown as { setWidget?: (k: string, v: string[] | undefined) => void }).setWidget?.(CHECK_WIDGET_KEY, lines); } catch {}
}

function notifyOffline(ctx: ExtensionContext): void {
  ctx.ui.notify(`KVDeck daemon offline (${KVDECKD_URL})`, "warning");
  setBadge(ctx, null);
}

export default function kvdeckExtension(pi: ExtensionAPI): void {
  let lastFlareExtra: FlareExtraBody | null = null;
  const pendingMemo = new Map<string, MemoResult>();

  // Local KVDeck Flare provider (1M contextWindow matching live Flare, 256k maxTokens standing policy)
  pi.registerProvider("kvdeck-flare", {
    name: "KVDeck Flare",
    baseUrl: `${KVDECKD_URL}/v1/kvdeck/flare/v1`,
    apiKey: process.env.KVDECK_API_KEY || "kvdeck-local",
    api: "openai-completions",
    models: [
      {
        type: "chat",
        id: "qwen4-35b-a3b",
        name: "Qwen4-35B-A3B (KVDeck Flare)",
        reasoning: true,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: DEFAULT_CONTEXT_WINDOW,
        maxTokens: DEFAULT_MAX_TOKENS,
      },
    ],
  });

  // Session start: check daemon health (degrades cleanly to [KVDeck offline])
  pi.on("session_start", async (_event, ctx) => {
    const status = await kvRequest<KVDeckStatus>("GET", "/v1/kvdeck/status", undefined, undefined, 1500);
    setBadge(ctx, status);
  });

  // Two-Plane prefix-cache-safe layout + native pi 1.9.0 system.sections support + Law #15 notices
  pi.on("context_with_system", async (event, ctx) => {
    const msgs = event.messages;
    if (!Array.isArray(msgs) || msgs.length === 0) return;

    const first = msgs[0] as Record<string, unknown>;
    const rawContent = first?.role === "system" ? extractText(first.content) : "";
    const hasStructuredSections =
      first?.role === "system" && !rawContent.trim() && Boolean(first.sections) && typeof first.sections === "object" && !Array.isArray(first.sections);
    const split = hasStructuredSections ? extractSystemSections(first.sections as Record<string, unknown>) : null;
    const sysPrompt = split ? split.t0_text : rawContent;

    let userText = "";
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i] as Record<string, unknown>;
      if (m?.role === "user") {
        userText = extractText(m.content);
        if (userText) break;
      }
    }

    const reqBody: Record<string, unknown> = { messages: msgs, system_prompt: sysPrompt, model: ctx.model?.id, user_text: userText };
    if (split) reqBody.system_sections = { immutable_t0: split.immutable_t0, volatile_project: split.volatile_project };

    const prepared = await kvRequest<PrepareResp>("POST", "/v1/kvdeck/prepare_turn", reqBody, ctx.signal);
    if (!prepared) {
      setBadge(ctx, null);
      return;
    }
    setBadge(ctx, prepared.status);
    if (!prepared.ok) return;

    lastFlareExtra = prepared.flare_extra_body ?? null;
    const updated = msgs.map((m) => ({ ...(m as Record<string, unknown>) }));
    if (updated[0]?.role === "system") {
      if (hasStructuredSections && prepared.kvdeck_sections && typeof prepared.kvdeck_sections === "object") {
        // Preserve pi 1.9.0 native sections & empty content so T0 prefix keeps 100% cacheRead hits
        updated[0].content = "";
        updated[0].sections = { ...(first.sections as Record<string, unknown>), ...prepared.kvdeck_sections };
      } else if (typeof prepared.system_prompt === "string" && prepared.system_prompt) {
        updated[0].content = prepared.system_prompt;
      }
    }
    // Notices and events. The daemon gives the same text for the same message every time, so nothing earlier ever changes.
    for (const { index, text } of prepared.added ?? []) {
      const msg = updated[index];
      if (!msg) continue;
      if (Array.isArray(msg.content)) msg.content = [...msg.content, { type: "text", text: `\n\n${text}` }];
      else msg.content = msg.content ? `${msg.content}\n\n${text}` : text;
    }
    return { messages: updated as typeof event.messages };
  });

  // Add what the daemon wants in the request (nothing about stored files today: Pi works with text) + enforce 256k output allowance on outgoing provider payloads
  pi.on("before_provider_request", async (event, ctx) => {
    if (!event.payload || typeof event.payload !== "object" || Array.isArray(event.payload)) return;
    if (ctx.model?.provider !== "kvdeck-flare") return;

    const payload = { ...(event.payload as Record<string, unknown>) };
    if (!lastFlareExtra) {
      const prepared = await kvRequest<PrepareResp>("POST", "/v1/kvdeck/prepare_turn", {
        fields_only: true,
      }, ctx.signal);
      if (prepared?.ok && prepared.flare_extra_body) {
        lastFlareExtra = prepared.flare_extra_body;
        setBadge(ctx, prepared.status);
      }
    }

    const reqMax = Number(payload.max_tokens ?? payload.max_completion_tokens ?? 0);
    if (!Number.isFinite(reqMax) || reqMax < MIN_THINKING_MAX_TOKENS) payload.max_tokens = DEFAULT_MAX_TOKENS;
    if (lastFlareExtra) {
      if (lastFlareExtra.kvlink_view_id && !payload.kvlink_view_id) payload.kvlink_view_id = lastFlareExtra.kvlink_view_id;
      if (lastFlareExtra.compose_mode && !payload.compose_mode) payload.compose_mode = lastFlareExtra.compose_mode;
      if (Array.isArray(lastFlareExtra.brick_ids) && lastFlareExtra.brick_ids.length > 0 && !payload.brick_ids) payload.brick_ids = lastFlareExtra.brick_ids;
    }
    return payload;
  });

  // Intercept memoizable pytest bash calls & tell the daemon which files Pi knows
  pi.on("tool_call", async (event, ctx) => {
    if (!isToolCallEventType("bash", event) && !isToolCallEventType("read", event)) return;
    const resp = await kvRequest<ToolBeforeResp>("POST", "/v1/kvdeck/tool_before", {
      tool_name: event.toolName, tool_call_id: event.toolCallId, input: event.input, cwd: ctx.cwd,
    }, ctx.signal);
    if (!resp || !resp.ok) return;
    setBadge(ctx, resp.status);
    if (isToolCallEventType("bash", event) && resp.handled && resp.result) {
      pendingMemo.set(event.toolCallId, resp.result);
      event.input.command = ":";
    }
  });

  // Swap in memoized pytest results & run AST-CoW + Law #15 notices on write/edit/bash
  pi.on("tool_result", async (event, ctx) => {
    const memo = pendingMemo.get(event.toolCallId);
    if (memo) {
      pendingMemo.delete(event.toolCallId);
      const base = event.details && typeof event.details === "object" ? (event.details as Record<string, unknown>) : {};
      return {
        content: [{ type: "text", text: memo.text }],
        isError: Boolean(memo.is_error),
        details: { ...base, kvdeck_memoized: true, cache_key: memo.cache_key, footprint_files: memo.footprint_files ?? [] },
      };
    }
    if (event.toolName !== "write" && event.toolName !== "edit" && event.toolName !== "bash") return;
    const resp = await kvRequest<ToolAfterResp>("POST", "/v1/kvdeck/tool_after", {
      tool_name: event.toolName, tool_call_id: event.toolCallId, input: event.input, is_error: event.isError, cwd: ctx.cwd,
    }, ctx.signal);
    if (!resp || !resp.ok) return;
    setBadge(ctx, resp.status);
    if (resp.declarative_notice) return { content: [...event.content, { type: "text", text: `\n\n${resp.declarative_notice}` }] };
  });

  // Replace passive compaction with KVDeck's 75% Δ_goodies wrap + .kvcore/ SHA-256 checkpoint
  pi.on("session_before_compact", async (event, ctx) => {
    const resp = await kvRequest<CompactResp>("POST", "/v1/kvdeck/compact", {
      reason: event.reason, custom_instructions: event.customInstructions, current_tokens: event.preparation.tokensBefore,
    }, event.signal, 15_000);
    if (!resp || !resp.ok || !resp.summary) return;
    setBadge(ctx, resp.status);
    return { compaction: { summary: resp.summary, firstKeptEntryId: event.preparation.firstKeptEntryId, tokensBefore: event.preparation.tokensBefore } };
  });

  // Synchronize /tree, /switch, and /fork with KVOSRuntime SessionTree & .kvcore/
  pi.on("session_tree", async (event, ctx) => {
    const r = await kvRequest<{ status?: KVDeckStatus }>("POST", "/v1/kvdeck/tree_sync", { event: "session_tree", leaf_id: event.newLeafId, old_leaf_id: event.oldLeafId });
    if (r?.status) setBadge(ctx, r.status);
  });
  pi.on("session_before_switch", async (event, ctx) => {
    const r = await kvRequest<{ status?: KVDeckStatus }>("POST", "/v1/kvdeck/tree_sync", { event: "session_before_switch", reason: event.reason, target_session_file: event.targetSessionFile });
    if (r?.status) setBadge(ctx, r.status);
  });
  pi.on("session_before_fork", async (event, ctx) => {
    const r = await kvRequest<{ status?: KVDeckStatus }>("POST", "/v1/kvdeck/tree_sync", { event: "session_before_fork", entry_id: event.entryId, position: event.position });
    if (r?.status) setBadge(ctx, r.status);
  });

  // Slash commands: /check, /canary, /soul, /core, /wrap, /ask, /beam-save, /beam-back, /bridge, /handoff
  pi.registerCommand("check", {
    description: "Run blind clean-room Ritual #4 red-team audit on a file or workspace git diff (/check [file_or_diff])",
    handler: async (args, ctx) => {
      const resp = await kvRequest<CheckResp>("POST", "/v1/kvdeck/check", { target: args.trim() || undefined, timeout_s: CHECK_SECONDS }, undefined, ANSWER_TIMEOUT_MS);
      if (!resp) return notifyOffline(ctx);
      if (resp.status) setBadge(ctx, resp.status);
      if (!resp.ok && !resp.verdict) return ctx.ui.notify(resp.error || "Blind /check audit failed", "error");
      setCheckWidget(ctx, resp);
      const verdict = String(resp.verdict || "FAIL").toUpperCase();
      ctx.ui.notify(resp.summary || `[/check ${verdict}] ${resp.findings_count ?? 0} finding(s)`, verdict === "FAIL" ? "error" : verdict === "WARN" ? "warning" : "info");
    },
  });

  pi.registerCommand("canary", {
    description: "Run Sensor #1 3-second anti-sandbagging Boot Canary against the active backend",
    handler: async (_args, ctx) => {
      const resp = await kvRequest<CanaryResp>("GET", "/v1/kvdeck/canary", undefined, undefined, 4500);
      if (!resp) return notifyOffline(ctx);
      ctx.ui.notify(resp.badge || `Canary: ${resp.ok ? "PASS" : "FAIL"}`, resp.ok ? "info" : "error");
    },
  });

  pi.registerCommand("soul", {
    description: "Hot-swap KVDeck .kvcore 01_soul/ preset while preserving 02_episodic/",
    handler: async (args, ctx) => {
      const target = args.trim();
      const resp = await kvRequest<SoulResp>("POST", "/v1/kvdeck/soul", { soul: target });
      if (!resp) return notifyOffline(ctx);
      if (resp.status) setBadge(ctx, resp.status);
      const avail = resp.available || resp.available_souls || [];
      if (!resp.ok) return ctx.ui.notify(`${resp.error || "Soul swap failed"}${avail.length ? ` | Available: ${avail.join(", ")}` : ""}`, "error");
      if (!target || target === "list") return ctx.ui.notify(`Active soul: ${resp.soul} | Available: ${avail.join(", ")}`, "info");
      ctx.ui.notify(`Soul swapped: ${resp.old_soul_id} -> ${resp.new_soul_id} (SHA ${(resp.core_sha256 || "").slice(0, 12)}, episodic=${resp.history_preserved})`, "info");
    },
  });

  pi.registerCommand("core", {
    description: "Inspect KVDeck .kvcore/ SHA-256, watched files, AST-CoW stats, and fill %",
    handler: async (_args, ctx) => {
      const status = await kvRequest<KVDeckStatus>("GET", "/v1/kvdeck/status");
      setBadge(ctx, status);
      if (!status || !status.ok) return ctx.ui.notify(`KVDeck daemon offline (${KVDECKD_URL})`, "warning");
      ctx.ui.notify(`${status.status_line} | alert=${status.alert_level || "GREEN"} ${status.joins_stored_files ? "bricks" : "files watched"}=${status.mounted_bricks.length} skips=${status.ast_skips} refreshes=${status.ast_refreshes}`, "info");
    },
  });

  pi.registerCommand("wrap", {
    description: "Execute KVDeck deliberate 75% Δ_goodies wrap + .kvcore/ SHA-256 checkpoint",
    handler: async (args, ctx) => {
      const resp = await kvRequest<CompactResp>("POST", "/v1/kvdeck/compact", { reason: "manual_wrap", delta_goodies: args.trim() || undefined }, undefined, 15_000);
      if (!resp) return notifyOffline(ctx);
      if (resp.status) setBadge(ctx, resp.status);
      if (!resp.ok) return ctx.ui.notify(resp.error || "KVDeck wrap failed", "error");
      ctx.ui.notify(`KVDeck wrapped & checkpointed .kvcore @ ${resp.core_sha256.slice(0, 12)}`, "info");
    },
  });

  pi.registerCommand("beam-save", {
    description: "Save an atomic Transporter Pattern Buffer snapshot (files + .kvcore SHA)",
    handler: async (args, ctx) => {
      const resp = await kvRequest<BeamSaveResp>("POST", "/v1/kvdeck/beam_save", { label: args.trim() || undefined });
      if (!resp) return notifyOffline(ctx);
      if (resp.status) setBadge(ctx, resp.status);
      if (!resp.ok || !resp.pattern) return ctx.ui.notify(resp.error || "Pattern save failed", "error");
      ctx.ui.notify(`Pattern saved: ${resp.pattern.pattern_id} (${resp.pattern.label}, ${resp.pattern.file_count} files, ${resp.pattern.elapsed_ms}ms)`, "info");
    },
  });

  pi.registerCommand("beam-back", {
    description: "Restore workspace + .kvcore from Pattern Buffer while preserving an Obstruction->Pivot scar",
    handler: async (args, ctx) => {
      const resp = await kvRequest<BeamRestoreResp>("POST", "/v1/kvdeck/beam_restore", { pattern_id: "latest", reason: args.trim() || undefined });
      if (!resp) return notifyOffline(ctx);
      if (resp.status) setBadge(ctx, resp.status);
      if (!resp.ok) return ctx.ui.notify(resp.error || "Pattern restore failed", "error");
      ctx.ui.notify(`Beamed back to ${resp.pattern_id} (${resp.label}): restored=${resp.restored_files?.length ?? 0}, removed=${resp.removed_files?.length ?? 0}, scar=${resp.scar_recorded}${resp.note ? `. ${resp.note}` : ""}`, resp.left_files?.length ? "warning" : "info");
    },
  });

  pi.registerCommand("bridge", {
    description: "Display the LCARS Tactical Bridge HUD strip and Defcon alert status",
    handler: async (_args, ctx) => {
      const resp = await kvRequest<BridgeResp>("GET", "/v1/kvdeck/bridge");
      if (!resp) return notifyOffline(ctx);
      if (resp.status) setBadge(ctx, resp.status);
      ctx.ui.notify(resp.hud_line || `Alert=${resp.alert_level || "GREEN"}`, resp.alert_level === "RED" ? "error" : resp.alert_level === "YELLOW" ? "warning" : "info");
    },
  });

  pi.registerCommand("handoff", {
    description: "Generate Captain's Log Stardate Shift Handoff markdown report",
    handler: async (args, ctx) => {
      const note = args.trim();
      const resp = note ? await kvRequest<HandoffResp>("POST", "/v1/kvdeck/handoff", { note }) : await kvRequest<HandoffResp>("GET", "/v1/kvdeck/handoff");
      if (!resp) return notifyOffline(ctx);
      if (resp.status) setBadge(ctx, resp.status);
      if (!resp.ok) return ctx.ui.notify(resp.error || "Shift handoff failed", "error");
      ctx.ui.notify(resp.markdown || `Stardate ${resp.stardate} handoff ready`, "info");
    },
  });

  pi.registerCommand("ask", {
    description: "Escalate a surgical ~10k-tok dossier to KVDeck consult_oracle (/ask [template:] <question>)",
    handler: async (args, ctx) => {
      const raw = args.trim();
      if (!raw) return ctx.ui.notify(`Usage: /ask [${ORACLE_TEMPLATES.join("|")}:] <question>`, "info");
      let template: string | undefined;
      let question = raw;
      for (const tpl of ORACLE_TEMPLATES) {
        if (raw.startsWith(`${tpl}:`)) { template = tpl; question = raw.slice(tpl.length + 1).trim(); break; }
      }
      const resp = await kvRequest<OracleResp>("POST", "/v1/kvdeck/oracle", { question, template }, undefined, ANSWER_TIMEOUT_MS);
      if (!resp) return notifyOffline(ctx);
      if (resp.status) setBadge(ctx, resp.status);
      if (!resp.ok) return ctx.ui.notify(resp.error || "Oracle escalation unavailable", "warning");
      ctx.ui.notify(`Oracle (${resp.dossier?.est_tokens ?? "?"} tok): ${resp.answer || "(empty)"}`, "info");
    },
  });

  // Model-callable consult_oracle tool
  pi.registerTool({
    name: "consult_oracle",
    label: "Consult KVDeck Oracle",
    description: "Escalate a hard engineering question with a ~10k-token KVDeck L3 dossier to the configured cloud oracle.",
    promptSnippet: "Escalate a hard debugging or design question via KVDeck's compressed L3 dossier",
    promptGuidelines: ["Use consult_oracle when stuck on a subtle invariant or architecture question that benefits from a compressed L3 dossier review."],
    parameters: Type.Object({
      question: Type.String({ description: "Specific engineering question for the oracle" }),
      template: Type.Optional(StringEnum(ORACLE_TEMPLATES)),
      failing_traceback: Type.Optional(Type.String({ description: "Optional failing test traceback" })),
      budget_tokens: Type.Optional(Type.Integer({ minimum: 512, maximum: 32_768 })),
    }),
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const resp = await kvRequest<OracleResp>("POST", "/v1/kvdeck/oracle", {
        question: params.question, template: params.template, failing_traceback: params.failing_traceback, budget_tokens: params.budget_tokens,
      }, signal, ANSWER_TIMEOUT_MS);
      if (!resp) return { content: [{ type: "text", text: `KVDeck daemon offline at ${KVDECKD_URL}` }], details: { offline: true }, isError: true };
      if (resp.status) setBadge(ctx, resp.status);
      if (!resp.ok) return { content: [{ type: "text", text: resp.error || "Oracle escalation failed" }], details: { dossier: resp.dossier }, isError: true };
      return { content: [{ type: "text", text: resp.answer || "" }], details: { max_tokens: resp.max_tokens ?? DEFAULT_MAX_TOKENS, dossier: resp.dossier } };
    },
  });
}

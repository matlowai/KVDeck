import {
  type ExtensionAPI,
  type ExtensionContext,
  isToolCallEventType,
} from "@earendil-works/pi-coding-agent";
import { StringEnum } from "@earendil-works/pi-ai";
import { Type } from "typebox";

const KVDECKD_URL = (process.env.KVDECKD_URL || "http://127.0.0.1:18740").replace(/\/+$/, "");
const DEFAULT_MAX_TOKENS = 262_144;
const MIN_THINKING_MAX_TOKENS = 65_536;
const STATUS_KEY = "kvdeck";
const ORACLE_TEMPLATES = ["prove_or_refute", "hypothesis_drop", "adversarial_cheater"] as const;

type KVDeckStatus = {
  ok: boolean;
  tier: string;
  soul: string;
  model: string;
  core_sha256: string;
  core_sha256_short?: string;
  mounted_bricks: string[];
  ast_skips: number;
  ast_refreshes: number;
  context_fill_pct: number;
  status_line: string;
  available_souls?: string[];
};
type FlareExtraBody = { kvlink_view_id?: string; brick_ids?: string[]; compose_mode?: string; max_tokens?: number };
type MemoResult = { exit_code: number; text: string; is_error: boolean; footprint_files?: string[]; cache_key?: string };
type PrepareResp = { ok: boolean; system_prompt?: string; notices?: string[]; flare_extra_body?: FlareExtraBody; status?: KVDeckStatus };
type ToolBeforeResp = { ok: boolean; handled: boolean; result?: MemoResult; status?: KVDeckStatus };
type ToolAfterResp = { ok: boolean; declarative_notice?: string | null; status?: KVDeckStatus };
type CompactResp = { ok: boolean; summary: string; core_sha256: string; status?: KVDeckStatus };
type SoulResp = { ok: boolean; soul?: string; old_soul_id?: string; new_soul_id?: string; core_sha256?: string; history_preserved?: boolean; available_souls?: string[]; status?: KVDeckStatus; error?: string };
type OracleResp = { ok: boolean; answer?: string; error?: string; max_tokens?: number; dossier?: { est_tokens?: number }; status?: KVDeckStatus };

function makeSignal(parent?: AbortSignal, timeoutMs = 4000): AbortSignal {
  const timer = AbortSignal.timeout(timeoutMs);
  if (!parent) return timer;
  return typeof AbortSignal.any === "function" ? AbortSignal.any([parent, timer]) : parent;
}

async function kvRequest<T>(
  method: "GET" | "POST",
  path: string,
  body?: Record<string, unknown>,
  signal?: AbortSignal,
  timeoutMs = 4000,
): Promise<T | null> {
  try {
    const resp = await fetch(`${KVDECKD_URL}${path}`, {
      method,
      headers: method === "POST" ? { "Content-Type": "application/json" } : undefined,
      body: method === "POST" ? JSON.stringify(body ?? {}) : undefined,
      signal: makeSignal(signal, timeoutMs),
    });
    return resp.ok ? ((await resp.json()) as T) : null;
  } catch {
    return null;
  }
}

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((item) => (typeof item === "string" ? item : item && typeof item === "object" && typeof item.text === "string" ? item.text : ""))
    .filter(Boolean)
    .join("\n");
}

function setBadge(ctx: ExtensionContext, status: KVDeckStatus | null | undefined): void {
  if (!ctx.hasUI) return;
  const label = !status || !status.ok
    ? "[KVDeck offline]"
    : `KVDeck[${status.tier.toUpperCase()} ${status.soul}@${(status.core_sha256_short || status.core_sha256 || "").slice(0, 8)} b:${status.mounted_bricks?.length ?? 0} skip:${status.ast_skips} ctx:${Number(status.context_fill_pct ?? 0).toFixed(1)}%]`;
  try {
    ctx.ui.setStatus(STATUS_KEY, label);
  } catch {
    // Graceful degradation if UI footer is unavailable
  }
}

export default function kvdeckExtension(pi: ExtensionAPI): void {
  let lastFlareExtra: FlareExtraBody | null = null;
  const pendingMemo = new Map<string, MemoResult>();

  // Local KVDeck Flare provider (256k maxTokens, reasoning enabled)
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
        contextWindow: DEFAULT_MAX_TOKENS,
        maxTokens: DEFAULT_MAX_TOKENS,
      },
    ],
  });

  // Session start: check daemon health (degrades cleanly to [KVDeck offline])
  pi.on("session_start", async (_event, ctx) => {
    const status = await kvRequest<KVDeckStatus>("GET", "/v1/kvdeck/status", undefined, undefined, 1500);
    setBadge(ctx, status);
  });

  // Two-Plane prefix-cache-safe layout + .kvcore + pending Law #15 notices
  pi.on("context_with_system", async (event, ctx) => {
    const msgs = event.messages;
    if (!Array.isArray(msgs) || msgs.length === 0) return;

    const first = msgs[0] as Record<string, unknown>;
    const sysPrompt = first?.role === "system" ? extractText(first.content) : "";
    let userText = "";
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i] as Record<string, unknown>;
      if (m?.role === "user") {
        userText = extractText(m.content);
        if (userText) break;
      }
    }

    const prepared = await kvRequest<PrepareResp>(
      "POST",
      "/v1/kvdeck/prepare_turn",
      { messages: msgs, system_prompt: sysPrompt, model: ctx.model?.id, user_text: userText },
      ctx.signal,
    );
    if (!prepared || !prepared.ok) {
      setBadge(ctx, null);
      return;
    }

    lastFlareExtra = prepared.flare_extra_body ?? null;
    setBadge(ctx, prepared.status);

    const updated = msgs.map((m) => ({ ...(m as Record<string, unknown>) }));
    if (updated[0]?.role === "system" && typeof prepared.system_prompt === "string" && prepared.system_prompt) {
      updated[0].content = prepared.system_prompt;
    }
    if (Array.isArray(prepared.notices) && prepared.notices.length > 0) {
      const noticeBlock = `### DECLARATIVE FILE NOTICES\n${prepared.notices.join("\n")}`;
      for (let i = updated.length - 1; i >= 0; i--) {
        if (updated[i]?.role === "user") {
          const cur = updated[i].content;
          if (typeof cur === "string") updated[i].content = cur ? `${cur}\n\n${noticeBlock}` : noticeBlock;
          else if (Array.isArray(cur)) updated[i].content = [...cur, { type: "text", text: `\n\n${noticeBlock}` }];
          break;
        }
      }
    }
    return { messages: updated as typeof event.messages };
  });

  // Inject Flare KV view metadata + enforce 256k output allowance on outgoing provider payloads
  pi.on("before_provider_request", async (event, ctx) => {
    if (!event.payload || typeof event.payload !== "object" || Array.isArray(event.payload)) return;
    if (ctx.model?.provider !== "kvdeck-flare") return;

    const payload = { ...(event.payload as Record<string, unknown>) };
    if (!lastFlareExtra) {
      const prepared = await kvRequest<PrepareResp>(
        "POST",
        "/v1/kvdeck/prepare_turn",
        {
          messages: Array.isArray(payload.messages) ? payload.messages : [],
          system_prompt: "",
          model: typeof payload.model === "string" ? payload.model : ctx.model?.id,
          user_text: "",
        },
        ctx.signal,
      );
      if (prepared?.ok && prepared.flare_extra_body) {
        lastFlareExtra = prepared.flare_extra_body;
        setBadge(ctx, prepared.status);
      }
    }

    const reqMax = Number(payload.max_tokens ?? payload.max_completion_tokens ?? 0);
    if (!Number.isFinite(reqMax) || reqMax < MIN_THINKING_MAX_TOKENS) {
      payload.max_tokens = DEFAULT_MAX_TOKENS;
    }
    if (lastFlareExtra) {
      if (lastFlareExtra.kvlink_view_id && !payload.kvlink_view_id) payload.kvlink_view_id = lastFlareExtra.kvlink_view_id;
      if (lastFlareExtra.compose_mode && !payload.compose_mode) payload.compose_mode = lastFlareExtra.compose_mode;
      if (Array.isArray(lastFlareExtra.brick_ids) && lastFlareExtra.brick_ids.length > 0 && !payload.brick_ids) {
        payload.brick_ids = lastFlareExtra.brick_ids;
      }
    }
    return payload;
  });

  // Intercept memoizable pytest bash calls & track KV read mounts
  pi.on("tool_call", async (event, ctx) => {
    if (!isToolCallEventType("bash", event) && !isToolCallEventType("read", event)) return;
    const resp = await kvRequest<ToolBeforeResp>(
      "POST",
      "/v1/kvdeck/tool_before",
      { tool_name: event.toolName, tool_call_id: event.toolCallId, input: event.input, cwd: ctx.cwd },
      ctx.signal,
    );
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
    const resp = await kvRequest<ToolAfterResp>(
      "POST",
      "/v1/kvdeck/tool_after",
      { tool_name: event.toolName, tool_call_id: event.toolCallId, input: event.input, is_error: event.isError, cwd: ctx.cwd },
      ctx.signal,
    );
    if (!resp || !resp.ok) return;
    setBadge(ctx, resp.status);
    if (resp.declarative_notice) {
      return { content: [...event.content, { type: "text", text: `\n\n${resp.declarative_notice}` }] };
    }
  });

  // Replace passive compaction with KVDeck's 75% Δ_goodies wrap + .kvcore/ SHA-256 checkpoint
  pi.on("session_before_compact", async (event, ctx) => {
    const resp = await kvRequest<CompactResp>(
      "POST",
      "/v1/kvdeck/compact",
      { reason: event.reason, custom_instructions: event.customInstructions, current_tokens: event.preparation.tokensBefore },
      event.signal,
      15_000,
    );
    if (!resp || !resp.ok || !resp.summary) return;
    setBadge(ctx, resp.status);
    return {
      compaction: {
        summary: resp.summary,
        firstKeptEntryId: event.preparation.firstKeptEntryId,
        tokensBefore: event.preparation.tokensBefore,
      },
    };
  });

  // Synchronize /tree, /switch, and /fork with KVOSRuntime SessionTree & .kvcore/
  pi.on("session_tree", async (event, ctx) => {
    const r = await kvRequest<{ status?: KVDeckStatus }>("POST", "/v1/kvdeck/tree_sync", {
      event: "session_tree", leaf_id: event.newLeafId, old_leaf_id: event.oldLeafId,
    });
    if (r?.status) setBadge(ctx, r.status);
  });

  pi.on("session_before_switch", async (event, ctx) => {
    const r = await kvRequest<{ status?: KVDeckStatus }>("POST", "/v1/kvdeck/tree_sync", {
      event: "session_before_switch", reason: event.reason, target_session_file: event.targetSessionFile,
    });
    if (r?.status) setBadge(ctx, r.status);
  });

  pi.on("session_before_fork", async (event, ctx) => {
    const r = await kvRequest<{ status?: KVDeckStatus }>("POST", "/v1/kvdeck/tree_sync", {
      event: "session_before_fork", entry_id: event.entryId, position: event.position,
    });
    if (r?.status) setBadge(ctx, r.status);
  });

  // Slash commands: /soul, /core, /wrap, /ask
  pi.registerCommand("soul", {
    description: "Hot-swap KVDeck .kvcore 01_soul/ preset while preserving 02_episodic/",
    handler: async (args, ctx) => {
      const target = args.trim();
      const resp = await kvRequest<SoulResp>("POST", "/v1/kvdeck/soul", { soul: target });
      if (!resp) {
        ctx.ui.notify(`KVDeck daemon offline (${KVDECKD_URL})`, "warning");
        setBadge(ctx, null);
        return;
      }
      setBadge(ctx, resp.status);
      if (!resp.ok) {
        ctx.ui.notify(resp.error || "Soul swap failed", "error");
        return;
      }
      if (!target || target === "list") {
        ctx.ui.notify(`Active soul: ${resp.soul} | Available: ${(resp.available_souls || []).join(", ")}`, "info");
        return;
      }
      ctx.ui.notify(
        `Soul swapped: ${resp.old_soul_id} -> ${resp.new_soul_id} (SHA ${(resp.core_sha256 || "").slice(0, 12)}, episodic=${resp.history_preserved})`,
        "info",
      );
    },
  });

  pi.registerCommand("core", {
    description: "Inspect KVDeck .kvcore/ SHA-256, mounted bricks, AST-CoW stats, and fill %",
    handler: async (_args, ctx) => {
      const status = await kvRequest<KVDeckStatus>("GET", "/v1/kvdeck/status");
      setBadge(ctx, status);
      if (!status || !status.ok) {
        ctx.ui.notify(`KVDeck daemon offline (${KVDECKD_URL})`, "warning");
        return;
      }
      ctx.ui.notify(
        `${status.status_line} | bricks=${status.mounted_bricks.length} skips=${status.ast_skips} refreshes=${status.ast_refreshes}`,
        "info",
      );
    },
  });

  pi.registerCommand("wrap", {
    description: "Execute KVDeck deliberate 75% Δ_goodies wrap + .kvcore/ SHA-256 checkpoint",
    handler: async (args, ctx) => {
      const resp = await kvRequest<CompactResp>(
        "POST",
        "/v1/kvdeck/compact",
        { reason: "manual_wrap", delta_goodies: args.trim() || undefined },
        undefined,
        15_000,
      );
      if (!resp || !resp.ok) {
        ctx.ui.notify(`KVDeck wrap failed (daemon offline at ${KVDECKD_URL}?)`, "warning");
        return;
      }
      setBadge(ctx, resp.status);
      ctx.ui.notify(`KVDeck wrapped & checkpointed .kvcore @ ${resp.core_sha256.slice(0, 12)}`, "info");
    },
  });

  pi.registerCommand("ask", {
    description: "Escalate a surgical ~10k-tok dossier to KVDeck consult_oracle (/ask [template:] <question>)",
    handler: async (args, ctx) => {
      const raw = args.trim();
      if (!raw) {
        ctx.ui.notify(`Usage: /ask [${ORACLE_TEMPLATES.join("|")}:] <question>`, "info");
        return;
      }
      let template: string | undefined;
      let question = raw;
      for (const tpl of ORACLE_TEMPLATES) {
        if (raw.startsWith(`${tpl}:`)) {
          template = tpl;
          question = raw.slice(tpl.length + 1).trim();
          break;
        }
      }
      const resp = await kvRequest<OracleResp>("POST", "/v1/kvdeck/oracle", { question, template }, undefined, 60_000);
      if (!resp) {
        ctx.ui.notify(`KVDeck daemon offline (${KVDECKD_URL})`, "warning");
        return;
      }
      setBadge(ctx, resp.status);
      if (!resp.ok) {
        ctx.ui.notify(resp.error || "Oracle escalation unavailable", "warning");
        return;
      }
      ctx.ui.notify(`Oracle (${resp.dossier?.est_tokens ?? "?"} tok): ${resp.answer || "(empty)"}`, "info");
    },
  });

  // Model-callable consult_oracle tool
  pi.registerTool({
    name: "consult_oracle",
    label: "Consult KVDeck Oracle",
    description: "Escalate a hard engineering question with a ~10k-token KVDeck L3 dossier to the configured cloud oracle.",
    promptSnippet: "Escalate a hard debugging or design question via KVDeck's compressed L3 dossier",
    promptGuidelines: [
      "Use consult_oracle when stuck on a subtle invariant or architecture question that benefits from a compressed L3 dossier review.",
    ],
    parameters: Type.Object({
      question: Type.String({ description: "Specific engineering question for the oracle" }),
      template: Type.Optional(StringEnum(ORACLE_TEMPLATES)),
      failing_traceback: Type.Optional(Type.String({ description: "Optional failing test traceback" })),
      budget_tokens: Type.Optional(Type.Integer({ minimum: 512, maximum: 32_768 })),
    }),
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const resp = await kvRequest<OracleResp>(
        "POST",
        "/v1/kvdeck/oracle",
        {
          question: params.question,
          template: params.template,
          failing_traceback: params.failing_traceback,
          budget_tokens: params.budget_tokens,
        },
        signal,
        60_000,
      );
      if (!resp) {
        return { content: [{ type: "text", text: `KVDeck daemon offline at ${KVDECKD_URL}` }], details: { offline: true }, isError: true };
      }
      setBadge(ctx, resp.status);
      if (!resp.ok) {
        return { content: [{ type: "text", text: resp.error || "Oracle escalation failed" }], details: { dossier: resp.dossier }, isError: true };
      }
      return { content: [{ type: "text", text: resp.answer || "" }], details: { max_tokens: resp.max_tokens ?? DEFAULT_MAX_TOKENS, dossier: resp.dossier } };
    },
  });
}

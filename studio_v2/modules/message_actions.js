/**
 * KVDeck Studio v2 — Per-Message Hover Power Actions, Swipes, Display-Only Render Filters & 1-Click Export
 *
 * Clean-room KVDeck design:
 *  - Swipe-anchored state snapshots with preserved `fieldLocks` per `(messageId, swipeIndex)`
 *  - Display-ONLY post-render formatting (STRICTLY zero prompt/KV buffer mutation!)
 *  - 1-Click Export: Markdown, JSONL, Self-Contained HTML, and `.kvcore/` bundle
 */
import { copyCodeOf, copyText } from "./copy_text.js";
import { api } from "./api_client.js";
import { lookButton } from "./look_again.js";
import { downloadJson, escapeHtml, showToast } from "./utils.js";

const EXPORTS = { markdown: "Markdown (.md)", jsonl: "JSONL (.jsonl)", html: "Self-Contained HTML", kvcore: ".kvcore/ Bundle" };
const DISPLAY_FILTERS_KEY = "kvdeck_v2_display_filters";

export const DEFAULT_DISPLAY_FILTERS = {
  autoFoldThink: true,
  collapseMetaTags: false,
  styleDialogueQuotes: false,
  trimExtraBlankLines: true,
};

export function getDisplayFilters() {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(DISPLAY_FILTERS_KEY) : null;
    if (raw) return { ...DEFAULT_DISPLAY_FILTERS, ...JSON.parse(raw) };
  } catch { /* ignore */ }
  return { ...DEFAULT_DISPLAY_FILTERS };
}

export function saveDisplayFilters(next) {
  const merged = { ...DEFAULT_DISPLAY_FILTERS, ...(next || {}) };
  try { if (typeof localStorage !== "undefined") localStorage.setItem(DISPLAY_FILTERS_KEY, JSON.stringify(merged)); } catch { /* ignore */ }
  return merged;
}

/**
 * Display-ONLY post-render transform. Never mutates `turn.content` or any KV prompt payload!
 */
export function applyDisplayRenderFilters(rawText = "", filters = DEFAULT_DISPLAY_FILTERS, asHtml = escapeHtml) {
  let out = String(rawText || "");
  if (filters?.collapseMetaTags) {
    out = out.replace(/<(meta|note|ooc)>[\s\S]*?<\/\1>/gi, "[collapsed note]");
  }
  if (filters?.trimExtraBlankLines && !/^\s*(?:`{3}|~{3})/m.test(out)) { // code keeps its lines
    out = out.replace(/\n{3,}/g, "\n\n");
  }
  let html = asHtml(out);
  if (filters?.styleDialogueQuotes) {
    html = html.replace(/&quot;([^&]{2,260})&quot;/g, '<span class="msg-dialogue">&quot;$1&quot;</span>');
  }
  return html;
}

/** Ensure an assistant turn has swipe-anchored array + fieldLocks + per-swipe turn identity. */
export function ensureTurnSwipes(turn) {
  if (!turn.id) turn.id = `m_${Math.random().toString(36).slice(2, 10)}`;
  if (!Array.isArray(turn.swipes) || !turn.swipes.length) {
    turn.swipes = [
      {
        content: String(turn.content || ""),
        think: String(turn.think || ""),
        receipt: turn.receipt || null,
        fieldLocks: { ...(turn.fieldLocks || {}) },
        serverTurnId: turn.serverTurnId ?? null,
        turnIndex: turn.turnIndex ?? null,
        threadId: turn.threadId ?? null,
        localOnly: Boolean(turn.localOnly),
      },
    ];
    turn.activeSwipe = 0;
  }
  return turn;
}

/** Pure helper: step active swipe index and sync displayed content, turn identity, and fieldLocks. */
export function stepTurnSwipe(turn, delta) {
  ensureTurnSwipes(turn);
  const count = turn.swipes.length;
  if (count <= 1) return { changed: false, activeSwipe: 0, count };
  const prev = Number(turn.activeSwipe || 0);
  // Save current edit/fieldLocks/turn identity back to current swipe slot before switching
  turn.swipes[prev] = {
    ...turn.swipes[prev],
    content: turn.content,
    think: turn.think,
    receipt: turn.receipt,
    fieldLocks: { ...(turn.fieldLocks || turn.swipes[prev].fieldLocks || {}) },
    serverTurnId: turn.serverTurnId ?? turn.swipes[prev].serverTurnId ?? null,
    turnIndex: turn.turnIndex ?? turn.swipes[prev].turnIndex ?? null,
    threadId: turn.threadId ?? turn.swipes[prev].threadId ?? null,
    localOnly: Boolean(turn.localOnly),
  };
  const next = (prev + delta + count) % count;
  turn.activeSwipe = next;
  const target = turn.swipes[next];
  turn.content = target.content;
  turn.think = target.think;
  turn.receipt = target.receipt;
  turn.fieldLocks = { ...(target.fieldLocks || {}) };
  turn.serverTurnId = target.serverTurnId ?? null;
  turn.turnIndex = target.turnIndex ?? null;
  if (target.threadId) turn.threadId = target.threadId;
  turn.localOnly = Boolean(target.localOnly);
  return { changed: true, prev, activeSwipe: next, count, swipe: target };
}

/** Build 1-click export payload for Markdown, JSONL, Self-Contained HTML, or `.kvcore/`. */
export function buildChatExportBundle(turns = [], format = "markdown", { canonicalCore = null, title = "KVDeck Chat" } = {}) {
  const safeTurns = Array.isArray(turns) ? turns : [];
  if (format === "jsonl") {
    const content = safeTurns
      .map((t, i) => JSON.stringify({ index: i, id: t.id || `m_${i}`, role: t.role, content: t.content || "", activeSwipe: t.activeSwipe ?? 0, swipeCount: Array.isArray(t.swipes) ? t.swipes.length : 1, receipt: t.receipt || null }))
      .join("\n");
    return { filename: "kvdeck_chat.jsonl", mime: "application/x-ndjson", content };
  }
  if (format === "html") {
    const body = safeTurns.map((t) => `<section class="turn ${escapeHtml(t.role)}"><h3>${escapeHtml(t.role)}</h3><pre>${escapeHtml(t.content || "")}</pre></section>`).join("\n");
    const content = `<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>${escapeHtml(title)}</title><style>body{background:#0f0f11;color:#ececf1;font-family:system-ui,sans-serif;max-width:780px;margin:2rem auto;padding:0 1rem}pre{white-space:pre-wrap;font-family:inherit}.turn{padding:12px 16px;border-radius:12px;margin:12px 0;background:#1c1c21}.turn.user{background:#24242b}</style></head><body><h1>${escapeHtml(title)}</h1>${body}</body></html>`;
    return { filename: "kvdeck_chat.html", mime: "text/html", content };
  }
  if (format === "kvcore") {
    return {
      filename: "kvdeck_chat_kvcore.json",
      mime: "application/json",
      content: JSON.stringify({ schema: "kvdeck.kvcore.4layer.v1", exported_at_utc: new Date().toISOString(), canonical_core: canonicalCore || null, turns: safeTurns.map((t) => ({ id: t.id, role: t.role, content: t.content, activeSwipe: t.activeSwipe ?? 0 })) }, null, 2),
    };
  }
  const md = safeTurns
    .map((t) => `## ${t.role === "user" ? "User" : "Assistant"}\n\n${t.content || ""}\n`)
    .join("\n---\n\n");
  return { filename: "kvdeck_chat.md", mime: "text/markdown", content: `# ${title}\n\n${md}` };
}

function downloadText(filename, mime, content) {
  if (typeof document === "undefined" || typeof Blob === "undefined") return;
  const blob = new Blob([content], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/**
 * Resolve the server completed-turn count to retain when forking at chat row `idx`.
 * Server `fork_thread` slices `parent_turns[:turn_count]`:
 *   - Forking on an assistant row retains exchanges through that turn (inclusive).
 *   - Forking on a user row retains exchanges strictly before that turn.
 */
export function resolveForkTurnCount(chatTurns = [], idx = 0, serverTurns = []) {
  const rows = Array.isArray(chatTurns) ? chatTurns : [];
  const stored = Array.isArray(serverTurns) ? serverTurns : [];
  if (!rows.length || idx < 0 || idx >= rows.length) return 0;
  const row = rows[idx];
  const isMultiSwipe = Array.isArray(row?.swipes) && row.swipes.length > 1;
  const activeSwipeObj = isMultiSwipe ? row.swipes[Number(row.activeSwipe || 0)] : null;
  if (isMultiSwipe && activeSwipeObj?.localOnly) return null;
  const sid = String(
    (isMultiSwipe ? activeSwipeObj?.serverTurnId || activeSwipeObj?.turnId || activeSwipeObj?.turn_id : "") ||
      row?.serverTurnId ||
      row?.turnId ||
      row?.turn_id ||
      "",
  ).trim();
  if (sid && stored.length) {
    const sIdx = stored.findIndex((t) => String(t?.id || "") === sid);
    if (sIdx >= 0) {
      return row.role === "assistant" ? sIdx + 1 : sIdx;
    }
  }
  const tIdx = isMultiSwipe ? activeSwipeObj?.turnIndex ?? row?.turnIndex : row?.turnIndex;
  if (Number.isInteger(tIdx) && tIdx >= 0) {
    const count = row.role === "assistant" ? tIdx + 1 : tIdx;
    return stored.length ? Math.min(stored.length, count) : count;
  }
  if (isMultiSwipe) return null;
  const end = row?.role === "assistant" ? idx + 1 : idx;
  let completed = 0;
  for (let i = 0; i < end; i++) {
    const t = rows[i];
    if (t?.role === "assistant" && !t.streaming && !t.localOnly) completed += 1;
  }
  return stored.length ? Math.min(stored.length, completed) : completed;
}

export const resolveRewindTurnCount = resolveForkTurnCount;

/**
 * Resolve the server-stored turn ID (`turn_...`) for chat row `idx`.
 * Returns "" if no stored turn ID can be resolved (failing closed on multi-swipe rows).
 */
export function resolveStoredTurnId(chatTurns = [], idx = 0, serverTurns = []) {
  const rows = Array.isArray(chatTurns) ? chatTurns : [];
  const stored = Array.isArray(serverTurns) ? serverTurns : [];
  if (!rows.length || idx < 0 || idx >= rows.length) return "";
  const row = rows[idx];
  const isMultiSwipe = Array.isArray(row?.swipes) && row.swipes.length > 1;
  if (isMultiSwipe) {
    const activeSwipeObj = row.swipes[Number(row.activeSwipe || 0)];
    if (activeSwipeObj?.localOnly) return "";
    return String(
      activeSwipeObj?.serverTurnId || activeSwipeObj?.turnId || activeSwipeObj?.turn_id || row?.serverTurnId || "",
    ).trim();
  }
  const direct = String(row?.serverTurnId || row?.turnId || row?.turn_id || "").trim();
  if (direct) return direct;
  if (!stored.length) return "";
  let exchIdx = -1;
  if (Number.isInteger(row?.turnIndex) && row.turnIndex >= 0) {
    exchIdx = row.turnIndex;
  } else if (row?.role === "assistant") {
    const count = resolveForkTurnCount(rows, idx, []);
    exchIdx = typeof count === "number" && count > 0 ? count - 1 : -1;
  } else {
    const count = resolveForkTurnCount(rows, idx, []);
    exchIdx = typeof count === "number" ? count : -1;
  }
  if (exchIdx >= 0 && exchIdx < stored.length && stored[exchIdx]?.id) {
    return String(stored[exchIdx].id).trim();
  }
  return "";
}

/** Render calm hover-only action bar HTML for user or assistant turns. */
export function renderMessageActionBarHtml(turn, idx) {
  if (turn.streaming) return "";
  if (turn.role === "user") {
    return `
      <div class="msg-hover-bar" role="toolbar" aria-label="Message actions">
        <button type="button" class="msg-act-btn" data-msg-act="edit_rewind" data-msg-idx="${idx}" title="Change this question and ask again from here. What came after it goes.">Edit</button>
        <button type="button" class="msg-act-btn" data-msg-act="fork" data-msg-idx="${idx}" title="A new conversation that begins with everything up to here">Fork</button>
        <button type="button" class="msg-act-btn" data-msg-act="page_out" data-msg-idx="${idx}" title="The model no longer reads this question and its answer. They are kept.">Put away</button>
      </div>
    `;
  }
  ensureTurnSwipes(turn);
  const total = turn.swipes.length;
  const cur = Number(turn.activeSwipe || 0) + 1;
  const swipePager =
    total > 1
      ? `<span class="msg-swipe-pager"><button type="button" class="msg-act-btn" data-msg-act="swipe_prev" data-msg-idx="${idx}" aria-label="Previous swipe">◀</button><span class="mono muted-xs">${cur}/${total}</span><button type="button" class="msg-act-btn" data-msg-act="swipe_next" data-msg-idx="${idx}" aria-label="Next swipe">▶</button></span>`
      : "";
  return `
    <div class="msg-hover-bar" role="toolbar" aria-label="Assistant message actions">
      ${swipePager}
      <button type="button" class="msg-act-btn" data-msg-act="copy" data-msg-idx="${idx}">Copy</button><button type="button" class="msg-act-btn" data-msg-act="regenerate" data-msg-idx="${idx}">Regenerate</button>
      ${lookButton(turn, idx)}
      <details class="msg-more"><summary class="msg-act-btn">More</summary><div class="msg-more-row"><button type="button" class="msg-act-btn" data-msg-act="fork" data-msg-idx="${idx}">Fork</button>
      <button type="button" class="msg-act-btn" data-msg-act="inspect" data-msg-idx="${idx}">Inspect</button>
      <button type="button" class="msg-act-btn" data-msg-act="page_out" data-msg-idx="${idx}" title="The model no longer reads this question and its answer. They are kept.">Put away</button>
      <button type="button" class="msg-act-btn msg-act-accent" data-msg-act="challenge" data-msg-idx="${idx}">Challenge</button>
      <button type="button" class="msg-act-btn" data-msg-act="scout" data-msg-idx="${idx}">Scout / SR</button>
      <button type="button" class="msg-act-btn" data-msg-act="lock_fields" data-msg-idx="${idx}" title="Lock snapshot fields for this swipe">Lock</button>
      <select class="msg-export-select" data-msg-export="${idx}" aria-label="Export chat">
        <option value="">Export ▾</option>${Object.entries(EXPORTS).map(([kind, name]) => `<option value="${kind}">${name}</option>`).join("")}
      </select></div></details>
    </div>
  `;
}

export function createMessageActionsController({
  state, onRenderChat, onRegenerateTurn, onInspectTurn,
  onOpenChallenge, onSpeakTurn, onRefreshLight,
} = {}) {
  const $ = (id) => document.getElementById(id);

  async function handleAction(act, idx) {
    const turn = state.chatTurns[idx];
    if (!turn) return;
    if (act === "copy") return copyText(turn.content);
    if (["edit_rewind", "inspect", "fork", "page_out"].includes(act)) {
      const st = state.studioState;
      const thread = st?.threads?.find(t => t.id === st.activeThreadId);
      const id = turn.serverTurnId;
      if (turn.localOnly || !id || (turn.threadId && turn.threadId !== thread?.id) ||
          !thread?.turns?.some(t => t.id === id)) {
        showToast("This turn is not stored in the active thread", true);
        return;
      }
      if (act === "inspect") {
        onInspectTurn?.(id);
        return;
      }
      if (state.chatStreaming || state.changingThread) {
        showToast("Wait for the current turn or thread change to finish", true);
        return;
      }
    }

    if (act === "edit_rewind") {
      try {
        const threads = state.studioState?.threads || [];
        const activeId = state.studioState?.activeThreadId || null;
        const activeThread = threads.find((t) => t.id === activeId) || null;
        const turnCount = resolveRewindTurnCount(state.chatTurns, idx, activeThread?.turns || []);
        if (turnCount === null || turnCount === undefined) {
          showToast("Rewind blocked: turn has no resolved server identity", true);
          return;
        }
        const res = await api.rewindThread({ thread_id: activeThread?.id || undefined, turn_index: turnCount });
        if (!res || res.ok === false) throw new Error(res?.error || "Server rejected rewind");
        const inp = $("chat-input");
        if (state.studioState?.activeThreadId !== activeId) return;
        if (inp) {
          inp.value = turn.content || "";
          inp.dispatchEvent(new Event("input", { bubbles: true }));
          inp.focus();
        }
        state.chatTurns = state.chatTurns.slice(0, idx);
        onRenderChat?.();
        showToast(`Rewound conversation to exchange ${turnCount}`);
        await onRefreshLight?.();
      } catch (err) {
        showToast(`Rewind failed: ${err.message}`, true);
      }
      return;
    }

    if (act === "swipe_prev" || act === "swipe_next") {
      const prevSwipe = Number(turn.activeSwipe || 0);
      const res = stepTurnSwipe(turn, act === "swipe_prev" ? -1 : 1);
      if (res.changed) {
        try {
          const ack = await api.rollbackSnapshot({ message_id: turn.id, swipe_index: res.activeSwipe });
          if (!ack || ack.ok === false) throw new Error(ack?.error || "Snapshot rollback rejected");
          onRenderChat?.();
          showToast(`Swipe ${res.activeSwipe + 1}/${res.count} (snapshot restored)`);
        } catch (err) {
          stepTurnSwipe(turn, prevSwipe - res.activeSwipe);
          onRenderChat?.();
          showToast(`Swipe rollback failed: ${err.message}`, true);
        }
      }
      return;
    }

    if (act === "regenerate") {
      await onRegenerateTurn?.(idx);
      return;
    }

    if (act === "fork") {
      try {
        const threads = state.studioState?.threads || [];
        const activeId = state.studioState?.activeThreadId || null;
        const activeThread = threads.find((t) => t.id === activeId) || null;
        const turnCount = resolveForkTurnCount(state.chatTurns, idx, activeThread?.turns || []);
        if (turnCount === null || turnCount === undefined) {
          showToast("Fork failed: active swipe has no resolved server turn identity", true);
          return;
        }
        const res = await api.forkThread({
          thread_id: activeThread?.id || undefined,
          turn_count: turnCount,
          turn_index: turnCount,
          title: `Fork @ turn ${turnCount}`,
        });
        if (!res || res.ok === false) throw new Error(res?.error || "Server rejected fork request");
        showToast(`Forked thread branch @ turn ${turnCount}`);
        await onRefreshLight?.();
      } catch (err) {
        showToast(`Fork failed: ${err.message}`, true);
      }
      return;
    }

    if (act === "page_out") {
      try {
        const threads = state.studioState?.threads || [];
        const activeId = state.studioState?.activeThreadId || null;
        const activeThread = threads.find((t) => t.id === activeId) || null;
        const turnId = resolveStoredTurnId(state.chatTurns, idx, activeThread?.turns || []);
        if (!turnId) {
          showToast("Page out failed: turn has no stored server turn ID", true);
          return;
        }
        const res = await api.pageOutThread({
          thread_id: activeThread?.id || undefined,
          turn_id: turnId,
          save_episode: turn.role === "assistant",
        });
        if (!res || res.ok === false) throw new Error(res?.error || "Server rejected page out request");
        const savedId = res.turn_id || turnId;
        showToast(turn.role === "assistant" ? `Episode saved (${savedId})` : `Turn paged out (${savedId})`);
        await onRefreshLight?.();
      } catch (err) {
        showToast(`Page out failed: ${err.message}`, true);
      }
      return;
    }

    if (act === "challenge") {
      onOpenChallenge?.(turn, idx);
      return;
    }

    if (act === "scout") {
      onSpeakTurn?.(turn.content || "", { thinkTokens: (turn.think || "").length });
      try {
        const res = await api.runScout({ query: (turn.content || "").slice(0, 320) });
        showToast(`Scout pass complete (${res.hits?.length ?? res.status ?? "ready"})`);
      } catch {
        showToast("SR pass announced");
      }
      return;
    }

    if (act === "lock_fields") {
      ensureTurnSwipes(turn);
      const nextLocks = { ...(turn.fieldLocks || {}), content: true };
      try {
        const ack = await api.lockSnapshot({ message_id: turn.id, swipe_index: turn.activeSwipe, field_locks: nextLocks });
        if (!ack || ack.ok === false) throw new Error(ack?.error || "Snapshot lock rejected");
        turn.fieldLocks = nextLocks;
        turn.swipes[turn.activeSwipe].fieldLocks = { ...nextLocks };
        showToast(`Locked snapshot fields for swipe ${turn.activeSwipe + 1}`);
      } catch (err) {
        showToast(`Lock failed: ${err.message}`, true);
      }
    }
  }

  function wire() {
    $("chat-messages")?.addEventListener("click", (ev) => {
      copyCodeOf(ev.target);
      const btn = ev.target.closest("[data-msg-act]");
      if (btn) handleAction(btn.dataset.msgAct, Number(btn.dataset.msgIdx));
    });
    $("chat-messages")?.addEventListener("change", (ev) => {
      const sel = ev.target.closest("[data-msg-export]");
      if (!sel || !sel.value) return;
      const fmt = sel.value;
      sel.value = "";
      const bundle = buildChatExportBundle(state.chatTurns, fmt, {
        canonicalCore: state.canonicalCore,
        title: "KVDeck Session",
      });
      if (fmt === "kvcore") downloadJson(bundle.filename, JSON.parse(bundle.content));
      else downloadText(bundle.filename, bundle.mime, bundle.content);
      showToast(`Exported ${bundle.filename}`);
    });
  }

  return { wire, handleAction };
}

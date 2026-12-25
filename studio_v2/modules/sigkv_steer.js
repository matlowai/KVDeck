/**
 * KVDeck Studio v2 — Inline SIGKV Mid-<think> Steering & Multi-Slot Inspector Monitor
 *
 * Uses the server-issued confirm-token handshake (`GET /api/studio/sigkv/active`
 * -> `POST /api/studio/sigkv/hotswap`) so nudges never abort active streams.
 */
import { api } from "./api_client.js";
import { escapeHtml, showToast } from "./utils.js";

/** Pure helper: construct validated SIGKV hotswap payload with confirm_token. */
export function buildSigkvHotswapPayload({
  confirmToken,
  text,
  agentIds = [],
  all = true,
  exciseThinkMode = "none",
} = {}) {
  const tok = String(confirmToken || "").trim();
  if (!tok) {
    return { ok: false, error: "Missing SIGKV confirm_token" };
  }
  const nudge = String(text || "").trim();
  if (!nudge) {
    return { ok: false, error: "Steering nudge text is required" };
  }
  const payload = {
    confirm_token: tok,
    excise_think_mode: exciseThinkMode || "none",
    inject_text: nudge,
    nudge,
  };
  if (Array.isArray(agentIds) && agentIds.length) {
    payload.agent_ids = agentIds;
    payload.all = false;
  } else {
    payload.all = Boolean(all);
  }
  return { ok: true, payload };
}

export function createSigkvController({ state } = {}) {
  const $ = (id) => document.getElementById(id);
  let cachedActive = null;
  let lastError = null;
  let history = [];

  async function refreshActive() {
    try {
      cachedActive = await api.getSigkvActive();
      lastError = null;
      renderInspectorPane();
      return cachedActive;
    } catch (err) {
      lastError = err?.message || "SIGKV read failed";
      renderInspectorPane();
      return null;
    }
  }

  async function sendNudge(text, { agentIds = [] } = {}) {
    const clean = String(text || "").trim();
    if (!clean) return { ok: false, error: "Empty nudge" };
    const active = (await refreshActive()) || cachedActive || {};
    if (active.supported === false) {
      const msg = active.reason || "SIGKV mid-thought steering unsupported by active backend";
      showToast("This server cannot take a word in between. Your text stays in the box: stop the answer, or wait for its end.", true);
      return { ok: false, error: msg };
    }
    const built = buildSigkvHotswapPayload({
      confirmToken: active.confirm_token || active.confirmToken || "",
      text: clean,
      agentIds,
      all: !agentIds.length,
    });
    if (!built.ok) {
      showToast(`SIGKV unavailable: ${built.error}`, true);
      return built;
    }
    try {
      const res = await api.sigkvHotswap(built.payload);
      if (!res || res.ok === false) {
        const errMsg = res?.error || res?.reason || "SIGKV hotswap rejected by server";
        history.unshift({ ts: new Date().toLocaleTimeString(), text: clean, status: `error: ${errMsg}` });
        if (history.length > 16) history.pop();
        renderInspectorPane();
        showToast(`SIGKV hotswap rejected: ${errMsg}`, true);
        return { ok: false, error: errMsg, response: res };
      }
      history.unshift({ ts: new Date().toLocaleTimeString(), text: clean, status: "sent" });
      if (history.length > 16) history.pop();
      renderInspectorPane();
      showToast(`SIGKV injected mid-thought: "${clean.slice(0, 48)}"`);
      return { ok: true, response: res };
    } catch (err) {
      history.unshift({ ts: new Date().toLocaleTimeString(), text: clean, status: err.message });
      renderInspectorPane();
      showToast(`SIGKV hotswap: ${err.message}`, true);
      return { ok: false, error: err.message };
    }
  }

  function syncComposerStreamingMode(streaming) {
    const input = $("chat-input");
    const form = $("chat-form");
    if (!input) return;
    if (streaming) {
      input.placeholder = "Write to it while it works";
      refreshActive().then((active) => { // most servers cannot take a word in between
        if (active?.supported === false && state.chatStreaming) input.placeholder = "Your next question, when this answer has ended";
      });
      form?.classList.add("is-sigkv-streaming");
    } else {
      input.placeholder = state.ephemeralMode ? "Ask KVDeck (Incognito — non-persistent turns)" : "Ask KVDeck";
      form?.classList.remove("is-sigkv-streaming");
    }
  }

  function renderInspectorPane() {
    const host = $("sigkv-inspector-pane");
    if (!host) return;
    const slots = Array.isArray(cachedActive?.slots)
      ? cachedActive.slots
      : Array.isArray(cachedActive?.active)
        ? cachedActive.active
        : [];
    const unsupported = cachedActive?.supported === false;
    const hasTok = Boolean(cachedActive?.confirm_token);
    const tokLabel = lastError
      ? `Disconnected (${lastError})`
      : unsupported
        ? `Unsupported (${cachedActive?.reason || "backend lacks SIGKV"})`
        : hasTok
          ? "Armed (per-session token verified)"
          : cachedActive
            ? "Waiting for confirm token"
            : "Waiting for SIGKV status (click Refresh)";
    const slotCountBadge = lastError || unsupported || !cachedActive ? "n/a" : `${slots.length} live`;
    const emptySlotMsg = lastError
      ? `SIGKV status disconnected: ${escapeHtml(lastError)}`
      : unsupported
        ? `SIGKV unsupported on active backend: ${escapeHtml(cachedActive?.reason || "native SIGKV unavailable")}`
        : !cachedActive
          ? "Waiting for SIGKV status observation…"
          : "Connected · 0 active streaming slots right now.";
    host.innerHTML = `
      <div class="kv-mini">
        <div class="kv-mini-label">Confirm-Token Handshake</div>
        <div class="kv-mini-val">${escapeHtml(tokLabel)}</div>
      </div>
      <form id="sigkv-inspector-form" class="form-row" style="margin-top:8px;">
        <input id="sigkv-inspector-input" class="input" placeholder="Send SIGKV nudge to active slots…" />
        <button type="submit" class="btn btn-primary btn-sm"${unsupported ? " disabled" : ""}>Inject</button>
      </form>
      <div class="subcard" style="margin-top:8px;">
        <div class="subcard-title"><span>Active Multi-Slot Monitor</span><span class="pill pill-mono">${escapeHtml(slotCountBadge)}</span></div>
        ${
          slots.length
            ? slots
                .map(
                  (s) =>
                    `<div class="fact-row"><span class="mono">${escapeHtml(s.agent_id || s.slot_id || s.id || "slot")}</span><span class="muted-xs mono">${escapeHtml(s.phase || s.status || "active")}</span></div>`,
                )
                .join("")
            : `<div class="muted-xs">${emptySlotMsg}</div>`
        }
      </div>
      <div class="subcard" style="margin-top:8px;">
        <div class="subcard-title"><span>Recent SIGKV Nudges</span><span class="pill pill-mono">${history.length}</span></div>
        ${
          history.length
            ? history
                .map(
                  (h) =>
                    `<div class="ev-row"><div class="ev-row-head"><span class="mono">${escapeHtml(h.ts)}</span><span class="muted-xs">${escapeHtml(h.status)}</span></div><div class="ev-payload">${escapeHtml(h.text)}</div></div>`,
                )
                .join("")
            : `<div class="muted-xs">Type in the composer while streaming to steer mid-&lt;think&gt;.</div>`
        }
      </div>
    `;
  }

  function wire() {
    $("btn-sigkv-refresh")?.addEventListener("click", () => refreshActive());
    $("sigkv-inspector-pane")?.addEventListener("submit", (ev) => {
      if (ev.target.id !== "sigkv-inspector-form") return;
      ev.preventDefault();
      const inp = $("sigkv-inspector-input");
      const txt = inp?.value?.trim();
      if (!txt) return;
      inp.value = "";
      sendNudge(txt);
    });
    document.addEventListener("kvdeck:sigkv_nudge", (ev) => {
      if (ev.detail?.text) sendNudge(ev.detail.text);
    });
  }

  return { refreshActive, sendNudge, syncComposerStreamingMode, renderInspectorPane, wire };
}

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
  let history = [];

  async function refreshActive() {
    try {
      cachedActive = await api.getSigkvActive();
      renderInspectorPane();
      return cachedActive;
    } catch {
      return null;
    }
  }

  async function sendNudge(text, { agentIds = [] } = {}) {
    const clean = String(text || "").trim();
    if (!clean) return { ok: false, error: "Empty nudge" };
    const active = (await refreshActive()) || cachedActive || {};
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
      history.unshift({ ts: new Date().toLocaleTimeString(), text: clean, status: res?.ok === false ? "error" : "sent" });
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
      input.placeholder = "Steer mid-thought (SIGKV)… Enter injects without aborting";
      form?.classList.add("is-sigkv-streaming");
    } else {
      input.placeholder = state.ephemeralMode ? "Ask KVDeck (Incognito — zero episodic writes)" : "Ask KVDeck";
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
    const hasTok = Boolean(cachedActive?.confirm_token);
    host.innerHTML = `
      <div class="kv-mini">
        <div class="kv-mini-label">Confirm-Token Handshake</div>
        <div class="kv-mini-val">${hasTok ? "Armed (per-session token verified)" : "Standby (click Refresh)"}</div>
      </div>
      <form id="sigkv-inspector-form" class="form-row" style="margin-top:8px;">
        <input id="sigkv-inspector-input" class="input" placeholder="Send SIGKV nudge to active slots…" />
        <button type="submit" class="btn btn-primary btn-sm">Inject</button>
      </form>
      <div class="subcard" style="margin-top:8px;">
        <div class="subcard-title"><span>Active Multi-Slot Monitor</span><span class="pill pill-mono">${slots.length} live</span></div>
        ${
          slots.length
            ? slots
                .map(
                  (s) =>
                    `<div class="fact-row"><span class="mono">${escapeHtml(s.agent_id || s.slot_id || s.id || "slot")}</span><span class="muted-xs mono">${escapeHtml(s.phase || s.status || "active")}</span></div>`,
                )
                .join("")
            : `<div class="muted-xs">No active streaming slots detected right now.</div>`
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

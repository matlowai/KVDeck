/**
 * KVDeck Studio v2 — Wave E.2 Live OpenRouter Model Browser Helper
 *
 * Strictly gated behind `enable_cloud_models == true` (zero network fetches when off).
 */
import { escapeHtml, fmtCtx } from "./utils.js";

/** Pure helper: filter & sort catalog items client-side or render-ready. */
export function formatCatalogContext(ctxLen) {
  const n = Number(ctxLen || 0);
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n % 1_000_000 === 0 ? 0 : 1)}M`;
  return fmtCtx(n).replace(/ ctx$/, "") || `${Math.round(n / 1000)}k`;
}

/** OpenRouter's price for one token, as dollars for a million. */
const perMillion = (price) => `$${Number((Number(price) * 1e6).toPrecision(3))}`;

/** What OpenRouter's list says about a model. What it does not say is left out. */
export function modelLine(m) {
  const [asked, answered] = (m.price || []).map((p) => (p === "" ? NaN : Number(p)));
  const cost = m.free ? "Free" : asked < 0 || answered < 0 ? "No fixed price" : asked >= 0 && answered >= 0 ? `${perMillion(asked)} in, ${perMillion(answered)} out per 1M tokens` : "";
  return [cost, m.window ? `${formatCatalogContext(m.window)} context` : "", m.tools === false ? "cannot open files itself" : ""].filter(Boolean).join(" · ");
}

const link = (url, text) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${text}</a>`;

/** Where a person picks a free model. From these pages of OpenRouter as they stood on December 24, 2026; no page says what one particular free model does. */
export const freeModelsHtml = `Free models: some providers may log your text and train on it. Your
  ${link("https://openrouter.ai/settings/privacy", "privacy settings at OpenRouter")} decide that, separately for free models
  (${link("https://openrouter.ai/docs/guides/privacy/provider-logging", "what it says")}). Requests are
  ${link("https://openrouter.ai/docs/api/reference/limits", "limited per day")}.`;

/** Whether OpenRouter's sign-in can come back to KVDeck: it returns to localhost, which is KVDeck only in a browser on that computer. */
export const signInWorks = (host) => ["localhost", "127.0.0.1", "[::1]"].includes(host);

/** The account: signing in where that works, and a key everywhere. */
export function openRouterAccountHtml(orp, where = globalThis.location || {}) {
  return `
    ${signInWorks(where.hostname) ? `<div class="popover-row" style="flex-wrap:wrap;"><button type="button" id="btn-openrouter-pkce" class="btn btn-primary btn-sm">Sign in with OpenRouter</button></div>`
      : `<div class="muted-xs" role="note">You have KVDeck open from another device. Signing in at OpenRouter works only in a browser on the computer where KVDeck runs,
        because OpenRouter comes back to localhost. Here you can enter a key from ${link("https://openrouter.ai/settings/keys", "your OpenRouter account")}.${where.protocol === "http:" ? " This page is not encrypted (http), so enter it only in a network that you trust." : ""}</div>`}
    <form id="cloud-or-config-form" class="form-row" style="margin-top:8px;flex-wrap:wrap;gap:6px;align-items:center;">
      <input id="cloud-or-key" type="password" autocomplete="off" class="input input-sm mono" style="flex:1 1 200px;" placeholder="${orp.connected ? "Another OpenRouter key" : "OpenRouter key"} (server-side only)" aria-label="OpenRouter key" />
      <input id="cloud-or-model" class="input input-sm mono" style="flex:1 1 200px;" value="${escapeHtml(orp.default_model || "")}" placeholder="Model where there is no menu" aria-label="OpenRouter model where there is no menu" />
      <label style="display:inline-flex;align-items:center;gap:6px;white-space:nowrap;" title="External OpenRouter request cap per session (0 = unlimited; never applies to local models)">
        <span class="muted-xs">Req Cap (0=∞)</span>
        <input id="cloud-or-cap" type="number" min="0" class="input input-sm mono" style="width:76px;flex:0 0 auto;" value="${Number(orp.session_request_cap || 0)}" aria-label="OpenRouter session request cap" />
      </label>
      <button type="submit" class="btn btn-secondary btn-sm">Save</button>
      ${orp.connected ? `<button type="button" id="btn-openrouter-disconnect" class="btn btn-danger-ghost btn-sm">Disconnect</button>` : ""}
    </form>`;
}

export function renderOpenRouterCatalogHtml({
  models = [],
  query = "",
  freeOnly = false,
  sort = "newest",
  loading = false,
  error = "",
  trouble = "",
  totalCount = 0,
} = {}) {
  const rowsHtml = loading
    ? `<div class="muted-xs" style="padding:10px;">Loading OpenRouter catalog…</div>`
    : error
      ? `<div class="muted-xs" style="padding:10px;color:var(--amber);">${escapeHtml(error)}</div>`
      : models.length
        ? models
            .map(
              (m) => `
              <div class="or-model-row" data-or-model-row="${escapeHtml(m.id)}">
                <div class="or-model-meta">
                  <div class="or-model-name" title="${escapeHtml(m.name)}">${escapeHtml(m.name)}</div>
                  <div class="or-model-sub">
                    <span>${escapeHtml(m.id)}</span>
                    ${m.is_free ? `<span class="pill pill-emerald">FREE</span>` : ""}
                    ${m.release_date ? `<span>${escapeHtml(m.release_date)}</span>` : ""}
                    <span>${escapeHtml(formatCatalogContext(m.context_length))} ctx</span>
                  </div>
                </div>
                <div class="or-model-acts">
                  <button type="button" class="btn btn-secondary btn-xs" data-or-pick="use" data-model-id="${escapeHtml(m.id)}">Use</button>
                  <button type="button" class="btn btn-ghost btn-xs" data-or-pick="orchestrator" data-model-id="${escapeHtml(m.id)}" title="Set as Orchestrator">Orch</button>
                  <button type="button" class="btn btn-ghost btn-xs" data-or-pick="executor" data-model-id="${escapeHtml(m.id)}" title="Set as Executor">Exec</button>
                </div>
              </div>`,
            )
            .join("")
        : `<div class="muted-xs" style="padding:10px;">${totalCount ? "No model fits." : "Refresh shows the models of OpenRouter."}</div>`;

  return `
    <div class="subcard" style="margin-top:10px;">
      <div class="subcard-title">
        <span>Live OpenRouter Model Browser</span>
        <span class="pill pill-mono">${models.length}${totalCount ? ` / ${totalCount}` : ""}</span>
      </div>
      <div class="form-row" style="align-items:center;flex-wrap:wrap;gap:6px;">
        <input id="or-cat-search" type="search" class="input input-sm" style="flex:1 1 160px;" value="${escapeHtml(query)}" placeholder="Search models by name…" aria-label="Search OpenRouter models" />
        <button type="button" id="or-cat-free-pill" class="chip-btn${freeOnly ? " is-active" : ""}" style="flex:0 0 auto;" aria-pressed="${String(Boolean(freeOnly))}">Free only</button>
        <select id="or-cat-sort" class="select select-sm" aria-label="Sort OpenRouter models">
          <option value="newest"${sort === "newest" ? " selected" : ""}>Sort: Newest Released</option>
          <option value="context"${sort === "context" ? " selected" : ""}>Sort: Largest Context</option>
          <option value="name"${sort === "name" ? " selected" : ""}>Sort: Name</option>
          <option value="oldest"${sort === "oldest" ? " selected" : ""}>Sort: Oldest Released</option>
        </select>
        <button type="button" id="or-cat-refresh" class="btn btn-secondary btn-xs">Refresh</button>
      </div>
      ${trouble ? `<div class="muted-xs" role="status">${escapeHtml(trouble)}. This is the last list that KVDeck could read.</div>` : ""}
      ${models.some((m) => m.is_free) ? `<div class="muted-xs">${freeModelsHtml}</div>` : ""}
      <div id="or-catalog-list" class="or-catalog-list">${rowsHtml}</div>
    </div>`;
}

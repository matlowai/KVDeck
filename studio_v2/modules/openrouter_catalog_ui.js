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
  return fmtCtx(n) || `${Math.round(n / 1000)}k`;
}

export function renderOpenRouterCatalogHtml({
  models = [],
  query = "",
  freeOnly = false,
  sort = "newest",
  loading = false,
  error = "",
  totalCount = 0,
} = {}) {
  const rowsHtml = loading
    ? `<div class="muted-xs" style="padding:10px;">Loading OpenRouter catalog…</div>`
    : error
      ? `<div class="muted-xs" style="padding:10px;color:var(--amber);">${escapeHtml(error)}</div>`
      : models.length
        ? models
            .slice(0, 60)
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
        : `<div class="muted-xs" style="padding:10px;">Click Refresh to browse live OpenRouter models (filtered: ${models.length} / ${totalCount}).</div>`;

  return `
    <div class="subcard" style="margin-top:10px;">
      <div class="subcard-title">
        <span>Live OpenRouter Model Browser</span>
        <span class="pill pill-mono">${models.length}${totalCount ? ` / ${totalCount}` : ""}</span>
      </div>
      <div class="form-row" style="align-items:center;flex-wrap:wrap;gap:6px;">
        <input id="or-cat-search" type="search" class="input input-sm" style="flex:1 1 160px;" value="${escapeHtml(query)}" placeholder="Search models (e.g. intellect, qwen, claude)…" aria-label="Search OpenRouter models" />
        <button type="button" id="or-cat-free-pill" class="chip-btn${freeOnly ? " is-active" : ""}" style="flex:0 0 auto;" aria-pressed="${String(Boolean(freeOnly))}">Free Only</button>
        <select id="or-cat-sort" class="select select-sm" aria-label="Sort OpenRouter models">
          <option value="newest"${sort === "newest" ? " selected" : ""}>Sort: Newest Released</option>
          <option value="context"${sort === "context" ? " selected" : ""}>Sort: Largest Context</option>
          <option value="name"${sort === "name" ? " selected" : ""}>Sort: Name</option>
          <option value="oldest"${sort === "oldest" ? " selected" : ""}>Sort: Oldest Released</option>
        </select>
        <button type="button" id="or-cat-refresh" class="btn btn-secondary btn-xs">Refresh</button>
      </div>
      <div id="or-catalog-list" class="or-catalog-list">${rowsHtml}</div>
    </div>`;
}

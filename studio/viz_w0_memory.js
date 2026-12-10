/**
 * Wave 1 · Item #3 — Everyday-Chat `W0` Working Memory Card (Left Rail `KV Bus`)
 *
 * Renders a compact, collapsible `W0 Working Memory` card inside the Left Rail
 * `KV Bus` panel showing pinned `W0` entries, active token count vs soft budget,
 * recent promotions/evictions, quick pin/remove, and an informative empty state.
 */

const SECTION_META = [
  { key: "verified_facts", label: "Verified Facts", short: "Facts" },
  { key: "turn_capsules", label: "Micro-Compact Capsules", short: "Capsules" },
  { key: "active_hypotheses", label: "Active Hypotheses", short: "Hypotheses" },
  { key: "call_graph_links", label: "Call-Graph Links", short: "Links" },
  { key: "ruled_out", label: "Ruled-Out", short: "Ruled-Out" },
];

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Create a lightweight controller for the Left Rail `#w0-memory-rail-card`.
 */
export function createW0RailController(sdk, hostEl, { showBreadcrumb = () => {} } = {}) {
  let collapsed = false;
  let expandedItemIds = new Set();
  let lastSnapshot = null;

  function render(workingMemory) {
    if (!hostEl) return;
    const wm = workingMemory || lastSnapshot || {
      revision: 0,
      tokens: 0,
      budget_tokens: 600,
      item_count: 0,
      pinned_items: [],
      recent_events: [],
      sections: {},
    };
    lastSnapshot = wm;

    const secs = wm.sections || {};
    const allItems = Array.isArray(wm.pinned_items)
      ? wm.pinned_items
      : SECTION_META.flatMap((m) => (Array.isArray(secs[m.key]) ? secs[m.key] : []));
    const itemCount = wm.item_count !== undefined ? Number(wm.item_count) : allItems.length;
    const tokens = Number(wm.tokens || 0);
    const budget = Math.max(1, Number(wm.budget_tokens || 600));
    const fillPct = Math.min(100, Math.round((tokens / budget) * 100));
    const barCls = fillPct >= 95 ? "is-over" : fillPct >= 75 ? "is-warn" : "is-ok";
    const recentEvs = Array.isArray(wm.recent_events) ? wm.recent_events.slice(-4).reverse() : [];

    let bodyHtml = "";
    if (!collapsed) {
      let entriesHtml = "";
      if (!itemCount) {
        entriesHtml = `
          <div class="w0-rail-empty">
            No pinned <code>W0</code> facts yet. Pin key facts below or let the agent write via <code>kv.update_memory</code> so old turns can page out cleanly.
          </div>
        `;
      } else {
        entriesHtml = SECTION_META.map((sec) => {
          const items = Array.isArray(secs[sec.key]) ? secs[sec.key] : [];
          if (!items.length) return "";
          const rows = items
            .map((it) => {
              const id = String(it.id || "");
              const isExp = expandedItemIds.has(id);
              const txt = String(it.text || "");
              const preview = !isExp && txt.length > 84 ? `${txt.slice(0, 84)}…` : txt;
              return `
                <div class="w0-rail-item ${isExp ? "expanded" : ""}" data-w0-inspect="${esc(id)}" title="Click to expand/collapse full entry">
                  <div class="w0-rail-item-main">
                    <code class="w0-rail-id">${esc(id)}</code>
                    <span class="w0-rail-text">${esc(preview)}</span>
                  </div>
                  <div class="w0-rail-item-meta">
                    ${it.source_file ? `<span class="w0-rail-src" title="${esc(it.source_file)}">${esc(it.source_file)}</span>` : ""}
                    ${it.status ? `<span class="badge">${esc(it.status)}</span>` : ""}
                    <button type="button" class="btn btn-xs w0-rail-del" data-w0-remove="${esc(id)}" title="Remove from W0 Working Memory">✕</button>
                  </div>
                </div>
              `;
            })
            .join("");
          return `
            <div class="w0-rail-section">
              <div class="w0-rail-sec-lbl">${esc(sec.short)} <span class="muted-label">(${items.length})</span></div>
              ${rows}
            </div>
          `;
        }).join("");
      }

      const recentHtml = recentEvs.length
        ? `
          <div class="w0-rail-recent">
            <div class="w0-rail-sec-lbl">Recent Ops</div>
            ${recentEvs
              .map(
                (ev) => `
                  <div class="w0-rail-ev">
                    <span class="badge ${ev.kind === "evict" ? "badge-warn" : "badge-emerald"}">${esc(ev.kind)}</span>
                    <code>${esc(ev.id || "")}</code>
                    <span class="w0-rail-ev-txt">${esc(String(ev.text || "").slice(0, 48))}</span>
                  </div>
                `
              )
              .join("")}
          </div>
        `
        : "";

      bodyHtml = `
        <div class="w0-rail-body">
          <div class="w0-rail-budget">
            <div class="w0-rail-budget-track">
              <div class="w0-rail-budget-fill ${barCls}" style="width:${fillPct}%"></div>
            </div>
            <span class="w0-rail-budget-txt">${esc(tokens)} / ${esc(budget)}t</span>
          </div>
          <div class="w0-rail-entries">${entriesHtml}</div>
          ${recentHtml}
          <form class="w0-rail-add-form" id="w0-rail-add-form">
            <input id="w0-rail-add-input" class="input-compact w0-rail-add-input" type="text" placeholder="Pin fact to W0…" autocomplete="off" />
            <button type="submit" class="btn btn-xs btn-accent" title="Pin verified fact to W0 Working Memory">+ Pin</button>
          </form>
        </div>
      `;
    }

    hostEl.innerHTML = `
      <div class="w0-rail-hdr" id="w0-rail-toggle" role="button" tabindex="0" aria-expanded="${collapsed ? "false" : "true"}">
        <div class="w0-rail-hdr-left">
          <span class="w0-rail-chev">${collapsed ? "▸" : "▾"}</span>
          <span class="w0-rail-title">🧠 W0 Working Memory</span>
        </div>
        <div class="w0-rail-hdr-badges">
          <span class="badge ${itemCount > 0 ? "badge-emerald" : ""}">${esc(itemCount)} · ${esc(tokens)}t</span>
          <span class="badge">r${esc(wm.revision || 0)}</span>
        </div>
      </div>
      ${bodyHtml}
    `;

    const toggleEl = hostEl.querySelector("#w0-rail-toggle");
    const doToggle = () => {
      collapsed = !collapsed;
      render(lastSnapshot);
    };
    toggleEl?.addEventListener("click", doToggle);
    toggleEl?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        doToggle();
      }
    });

    hostEl.querySelectorAll("[data-w0-inspect]").forEach((row) => {
      row.addEventListener("click", (ev) => {
        if (ev.target.closest("button")) return;
        const id = row.dataset.w0Inspect;
        if (!id) return;
        if (expandedItemIds.has(id)) expandedItemIds.delete(id);
        else expandedItemIds.add(id);
        render(lastSnapshot);
      });
    });

    hostEl.querySelectorAll("[data-w0-remove]").forEach((btn) => {
      btn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const id = btn.dataset.w0Remove;
        if (!id) return;
        try {
          await sdk.memory.update([{ op: "remove", id }]);
          showBreadcrumb(`Removed ${id} from W0 Working Memory`);
          await sdk.refreshState();
        } catch (err) {
          showBreadcrumb(`W0 remove failed: ${err.message}`);
        }
      });
    });

    hostEl.querySelector("#w0-rail-add-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const inp = hostEl.querySelector("#w0-rail-add-input");
      const text = String(inp?.value || "").trim();
      if (!text) return;
      try {
        await sdk.memory.update([{ op: "add", section: "verified_facts", text }]);
        if (inp) inp.value = "";
        showBreadcrumb(`Pinned fact to W0 Working Memory`);
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`W0 pin failed: ${err.message}`);
      }
    });
  }

  return {
    render,
    setCollapsed(next) {
      collapsed = Boolean(next);
      render(lastSnapshot);
    },
    isCollapsed: () => collapsed,
  };
}

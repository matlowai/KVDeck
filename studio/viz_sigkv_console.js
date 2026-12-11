/**
 * KVLink Studio Wave 2 (Item #4):
 * Live Multi-Agent Slot Monitor & SIGKV Hot-Swap Console ("Thought-Stream Neurosurgery").
 *
 * Matches Helios `GET /v1/kv/active` (`KvActiveResponse`) & `POST /v1/kv/hotswap`
 * (`KvHotSwapRequest` / `KvHotSwapResponse`) via Studio's confirm-token & Sterile Cockpit
 * guarded proxy (`/api/studio/sigkv/active`, `/api/studio/sigkv/hotswap`).
 */

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtNum(n) {
  const v = Number(n);
  if (!Number.isFinite(v)) return "0";
  return Math.round(v).toLocaleString();
}

function fmtMs(ms) {
  const v = Number(ms);
  if (!Number.isFinite(v)) return "—";
  if (v < 10) return `${v.toFixed(2)}ms`;
  if (v < 1000) return `${v.toFixed(1)}ms`;
  return `${(v / 1000).toFixed(2)}s`;
}

function shortId(id, maxLen = 18) {
  const s = String(id || "");
  if (s.length <= maxLen) return s;
  return `${s.slice(0, maxLen - 1)}…`;
}

const MODE_LABELS = {
  none: "Swap Slot",
  rewind_to_prompt: "Rewind Live <think>",
  splice_pages: "Splice Pages",
};

/**
 * Update the subtle topbar `#sigkv-active-pill` from a `GET /api/studio/sigkv/active` payload.
 */
export function updateSigkvTopbarPill(pillEl, payload) {
  if (!pillEl) return;
  const supported = Boolean(payload && payload.supported);
  const active = Array.isArray(payload?.active) ? payload.active : [];
  const count = active.length;
  const sterileCount = active.filter((s) => s && s.thinking_open === false).length;
  const interruptibleCount = count - sterileCount;

  pillEl.classList.toggle("is-offline", !supported);
  pillEl.classList.toggle("has-active", supported && count > 0);
  pillEl.classList.toggle("has-sterile", supported && sterileCount > 0);

  if (!supported) {
    pillEl.textContent = "○ 0";
    pillEl.title =
      payload?.reason ||
      payload?.error ||
      "Helios SIGKV offline — click to inspect Live Decoding Agents console";
    return;
  }

  pillEl.textContent = count > 0 ? `● ${count} active` : "● 0";
  if (count === 0) {
    pillEl.title = "Helios SIGKV ready · 0 active decoding streams — click to open Live Decoding Agents console";
  } else {
    const names = active
      .slice(0, 4)
      .map((s) => `${s.agent_id || `slot#${s.slot}`}${s.thinking_open ? " (<think>)" : " (Sterile)"}`)
      .join(", ");
    pillEl.title = `SIGKV live: ${count} decoding (${interruptibleCount} interruptible, ${sterileCount} Sterile Cockpit) · ${names} — click to open console`;
  }
}

function collectBrickOptions(state) {
  const seen = new Set();
  const options = [];
  const pageMap = state?.brickPageMap || {};

  const pushBrick = (b, group) => {
    if (!b || !b.id) return;
    const wireId = String(b.helios_brick_id || b.id);
    if (seen.has(wireId)) return;
    seen.add(wireId);
    const pm = pageMap[b.id] || null;
    options.push({
      id: String(b.id),
      wireId,
      title: String(b.title || b.file || b.id),
      tier: String(b.tier || group),
      group,
      pages: Number(pm?.pages ?? b.pages ?? 0),
      tokens: Number(pm?.tokens ?? b.tokens ?? 0),
      pageStart: pm?.page_start ?? b.page_start ?? null,
      pageEnd: pm?.page_end ?? b.page_end ?? null,
    });
  };

  for (const b of state?.activeBricks || []) pushBrick(b, "Active Bus");
  for (const b of state?.vaultBricks || []) pushBrick(b, "Vault");
  return options;
}

/**
 * Mount the collapsible "Live Decoding Agents (SIGKV)" operator console inside KV Inspector.
 */
export function mountSigkvConsole(sdk, hostEl, opts = {}) {
  let collapsed = false;
  let loading = false;
  let sigkvData = null;
  let fetchError = null;
  let lastReceipt = null;
  let actionError = null;
  let submitting = false;
  const sterileUnlocked = new Set();
  // Active inline confirmation strip state:
  // { agentId, mode, pageStart, pageEnd, replacementBrickId, customBrickId, injectText, excisePageStart, excisePageEnd }
  let activeForm = null;

  function renderReceiptRow(rec, isLatest = false) {
    if (!rec) return "";
    const results = Array.isArray(rec.results) ? rec.results : [];
    const ok = Boolean(rec.ok);
    const modeLbl = MODE_LABELS[rec.excise_think_mode] || rec.excise_think_mode || "none";
    const summaryCells = results.length
      ? results
          .map((r) => {
            const stCls = r.status === "ok" && !r.error ? "badge-emerald" : "badge-danger";
            return `
              <div class="sigkv-rcpt-agent">
                <div class="sigkv-rcpt-top">
                  <span><code>${escHtml(r.agent_id || "agent")}</code> <span class="badge ${stCls}">${escHtml(r.status || "ok")}</span></span>
                  <span class="sigkv-mono"><strong>${escHtml(fmtMs(r.hotswap_ms))}</strong> · reused ${escHtml(fmtNum(r.shared_pages_reused))}p · alloc ${escHtml(fmtNum(r.allocated_pages))}p</span>
                </div>
                <div class="sigkv-rcpt-meta">
                  <span>paused @ ${escHtml(fmtNum(r.paused_at_generated_tokens))} gen (${escHtml(fmtNum(r.paused_at_consumed_tokens))} tot) → <strong>${escHtml(fmtNum(r.new_consumed_tokens))}t</strong></span>
                  <span>+${escHtml(fmtNum(r.injected_tokens))} inject · -${escHtml(fmtNum(r.excised_pages))}p excised</span>
                  ${r.new_checkpoint_id ? `<span title="${escHtml(r.new_checkpoint_id)}">ckpt <code>${escHtml(shortId(r.new_checkpoint_id, 14))}</code></span>` : ""}
                </div>
                ${r.error ? `<div class="sigkv-rcpt-err">${escHtml(r.error)}</div>` : ""}
              </div>
            `;
          })
          .join("")
      : `<div class="sigkv-rcpt-err">${escHtml(rec.error || "No per-agent results returned")}</div>`;

    return `
      <div class="sigkv-rcpt-card ${isLatest ? "is-latest" : ""} ${ok ? "is-ok" : "is-err"}">
        <div class="sigkv-rcpt-hdr">
          <span>
            <span class="badge ${ok ? "badge-emerald" : "badge-danger"}">${ok ? "✓ SIGKV OK" : "✕ SIGKV ERR"}</span>
            <span class="badge">${escHtml(modeLbl)}</span>
            ${rec.force_sterile_override ? `<span class="badge badge-warn">Sterile Override</span>` : ""}
          </span>
          <span class="sigkv-mono muted-label">total ${escHtml(fmtMs(rec.total_ms))}</span>
        </div>
        ${summaryCells}
      </div>
    `;
  }

  function renderConfirmStrip(slot, state) {
    if (!activeForm || activeForm.agentId !== slot.agent_id) return "";
    const isSterile = slot.thinking_open === false;
    const mode = activeForm.mode || "none";
    const modeLbl = MODE_LABELS[mode] || mode;
    const brickOpts = collectBrickOptions(state);
    const hasSelectedOpt = brickOpts.some((o) => o.wireId === activeForm.replacementBrickId);

    const optHtml = [
      `<option value="">— No brick swap (capsule / excise only) —</option>`,
      ...brickOpts.map((o) => {
        const rangeTxt = o.pageStart !== null && o.pageEnd !== null ? ` [${o.pageStart}..${o.pageEnd})` : "";
        const sel = o.wireId === activeForm.replacementBrickId ? "selected" : "";
        return `<option value="${escHtml(o.wireId)}" data-pstart="${o.pageStart ?? ""}" data-pend="${o.pageEnd ?? ""}" ${sel}>${escHtml(o.title)} (${escHtml(o.tier)} · ${escHtml(o.pages)}p${escHtml(rangeTxt)})</option>`;
      }),
    ].join("");

    return `
      <div class="sigkv-confirm-strip" data-sigkv-form="${escHtml(slot.agent_id)}">
        <div class="sigkv-confirm-hdr">
          <span>
            <strong>Confirm ${escHtml(modeLbl)}</strong> · target <code>${escHtml(slot.agent_id)}</code> (slot #${escHtml(slot.slot)})
          </span>
          <span class="badge ${isSterile ? "badge-warn" : "badge-emerald"}">
            ${isSterile ? "⚠ Sterile Override Armed" : "⚡ Interruptible <think>"}
          </span>
        </div>
        ${
          isSterile
            ? `<div class="sigkv-sterile-warn">Target stream has <code>thinking_open=false</code> (visible answer streaming). Proceeding sends <code>force_sterile_override: true</code>.</div>`
            : ""
        }
        <div class="sigkv-confirm-grid">
          <label class="sigkv-field">
            <span>Replacement Brick</span>
            <select class="select-compact" data-sigkv-input="replacementBrickId">${optHtml}</select>
          </label>
          <label class="sigkv-field">
            <span>Or Engine Brick ID</span>
            <input type="text" class="input-compact" data-sigkv-input="customBrickId" value="${escHtml(activeForm.customBrickId || (!hasSelectedOpt ? activeForm.replacementBrickId || "" : ""))}" placeholder="e.g. brick_v2" />
          </label>
          <label class="sigkv-field sigkv-field-sm">
            <span>page_start</span>
            <input type="number" min="0" class="input-compact" data-sigkv-input="pageStart" value="${escHtml(activeForm.pageStart ?? "")}" placeholder="0" />
          </label>
          <label class="sigkv-field sigkv-field-sm">
            <span>page_end</span>
            <input type="number" min="0" class="input-compact" data-sigkv-input="pageEnd" value="${escHtml(activeForm.pageEnd ?? "")}" placeholder="0" />
          </label>
          ${
            mode === "splice_pages"
              ? `
                <label class="sigkv-field sigkv-field-sm">
                  <span>excise_page_start</span>
                  <input type="number" min="0" class="input-compact" data-sigkv-input="excisePageStart" value="${escHtml(activeForm.excisePageStart ?? 0)}" />
                </label>
                <label class="sigkv-field sigkv-field-sm">
                  <span>excise_page_end</span>
                  <input type="number" min="1" class="input-compact" data-sigkv-input="excisePageEnd" value="${escHtml(activeForm.excisePageEnd ?? Math.max(1, slot.private_pages_count || 1))}" />
                </label>
              `
              : ""
          }
        </div>
        <label class="sigkv-field" style="margin-top:6px;">
          <span>Optional <code>&lt;kv_update&gt;</code> Capsule (<code>inject_text</code>)</span>
          <textarea class="input-compact sigkv-inject-input" rows="2" data-sigkv-input="injectText" placeholder="<kv_update reason=&quot;live_patch&quot;>Updated brick context mounted cleanly.</kv_update>">${escHtml(activeForm.injectText || "")}</textarea>
        </label>
        ${actionError ? `<div class="sigkv-rcpt-err" style="margin-top:5px;">${escHtml(actionError)}</div>` : ""}
        <div class="sigkv-confirm-actions">
          <span class="muted-label sigkv-mono">mode=${escHtml(mode)} · token=${sigkvData?.confirm_token ? "armed" : "missing"}</span>
          <span style="display:flex;gap:6px;">
            <button type="button" class="btn btn-xs" data-sigkv-cancel="1" ${submitting ? "disabled" : ""}>Cancel</button>
            <button type="button" class="btn btn-xs ${isSterile ? "btn-danger" : "btn-accent"}" data-sigkv-submit="1" ${submitting || !sigkvData?.confirm_token ? "disabled" : ""}>
              ${submitting ? "⏳ Executing SIGKV…" : `⚡ Confirm ${escHtml(modeLbl)}`}
            </button>
          </span>
        </div>
      </div>
    `;
  }

  function render(state = null) {
    if (!hostEl) return;
    const st = state || sdk.getState() || {};
    const supported = Boolean(sigkvData && sigkvData.supported);
    const active = Array.isArray(sigkvData?.active) ? sigkvData.active : [];
    const history = Array.isArray(sigkvData?.hotswap_history) ? sigkvData.hotswap_history : [];

    // Drop stale sterile overrides for agents that finished decoding
    const liveIds = new Set(active.map((s) => s.agent_id));
    for (const id of Array.from(sterileUnlocked)) {
      if (!liveIds.has(id)) sterileUnlocked.delete(id);
    }
    if (activeForm && !liveIds.has(activeForm.agentId)) {
      activeForm = null;
    }

    let hdrBadgeCls = "badge";
    let hdrBadgeTxt = loading ? "polling…" : "0 active";
    if (sigkvData) {
      if (!supported) {
        hdrBadgeCls = "badge badge-warn";
        hdrBadgeTxt = "SIGKV Offline";
      } else if (active.length > 0) {
        const hasSterile = active.some((s) => s.thinking_open === false);
        hdrBadgeCls = hasSterile ? "badge badge-warn" : "badge badge-emerald";
        hdrBadgeTxt = `● ${active.length} decoding`;
      } else {
        hdrBadgeCls = "badge badge-emerald";
        hdrBadgeTxt = "Ready · 0 active";
      }
    }

    let bodyHtml = "";
    if (!sigkvData && loading) {
      bodyHtml = `<div class="muted-label sigkv-empty">Probing Helios <code>GET /v1/kv/active</code>…</div>`;
    } else if (fetchError) {
      bodyHtml = `<div class="sigkv-empty sigkv-rcpt-err">SIGKV status check failed: ${escHtml(fetchError)}</div>`;
    } else if (!supported) {
      bodyHtml = `
        <div class="sigkv-empty">
          <div class="sigkv-empty-title">Helios <code>SIGKV</code> Mid-Decode Hot-Swap Inactive</div>
          <div class="muted-label">
            ${escHtml(sigkvData?.reason || sigkvData?.error || "Backend does not currently expose /v1/kv/active and /v1/kv/hotswap.")}
            Connect a live Helios build with <code>SIGKV</code> enabled to monitor active <code>&lt;think&gt;</code> streams,
            verify <strong>Sterile Cockpit</strong> locks, and run guarded mid-decode slot swaps.
          </div>
        </div>
      `;
    } else if (!active.length) {
      bodyHtml = `
        <div class="sigkv-empty">
          <div class="sigkv-empty-title">0 Active Decoding Streams</div>
          <div class="muted-label">
            Helios <code>SIGKV</code> is live and standing by. Start a chat turn or Split Swarm run to monitor
            per-slot <code>&lt;think&gt;</code> interruptibility, shared vs private KV page counts, and guarded hot-swaps.
          </div>
        </div>
      `;
    } else {
      const rowsHtml = active
        .map((slot) => {
          const isOpen = Boolean(slot.thinking_open);
          const isUnlocked = sterileUnlocked.has(slot.agent_id);
          const lockedOut = !isOpen && !isUnlocked;
          const sharedP = Math.max(0, Number(slot.shared_pages_count || 0));
          const privP = Math.max(0, Number(slot.private_pages_count || 0));
          const totP = Math.max(1, sharedP + privP);
          const sharedPct = (sharedP / totP) * 100;
          const privPct = (privP / totP) * 100;
          const isFormOpen = activeForm && activeForm.agentId === slot.agent_id;

          return `
            <div class="sigkv-slot-row ${isOpen ? "is-interruptible" : "is-sterile"} ${isFormOpen ? "is-editing" : ""}">
              <div class="sigkv-slot-top">
                <div class="sigkv-slot-id-group">
                  <strong class="sigkv-mono">${escHtml(slot.agent_id || `slot_${slot.slot}`)}</strong>
                  <span class="badge">slot #${escHtml(slot.slot)}</span>
                  <span class="badge badge-T1">${escHtml(slot.phase || "decoding")}</span>
                  <span class="badge" title="Completed SIGKV hot-swaps on this stream">swaps: ${escHtml(slot.hotswap_count ?? 0)}</span>
                </div>
                <div class="sigkv-slot-state-group">
                  ${
                    isOpen
                      ? `<span class="badge sigkv-badge-interruptible" title="thinking_open=true: safe mid-thought SIGKV hot-swap">⚡ Interruptible &lt;think&gt;</span>`
                      : `
                        <span class="badge sigkv-badge-sterile" title="thinking_open=false: visible answer streaming — destructive actions locked">🔒 Sterile Cockpit</span>
                        <button
                          type="button"
                          class="btn btn-xs ${isUnlocked ? "btn-danger" : ""}"
                          data-sigkv-unlock="${escHtml(slot.agent_id)}"
                          title="${isUnlocked ? "Re-lock Sterile Cockpit guard" : "Explicitly unlock Sterile Cockpit override for this slot"}"
                        >${isUnlocked ? "🔒 Re-Lock" : "🔓 Override"}</button>
                      `
                  }
                </div>
              </div>

              <div class="sigkv-slot-metrics">
                <span>Prompt <strong>${escHtml(fmtNum(slot.prompt_tokens))}t</strong></span>
                <span>Gen <strong>${escHtml(fmtNum(slot.generated_tokens))}t</strong> (${escHtml(fmtNum(slot.consumed_tokens))} tot)</span>
                <span>Shared <strong>${escHtml(fmtNum(sharedP))}p</strong> vs Private <strong>${escHtml(fmtNum(privP))}p</strong></span>
                ${slot.checkpoint_id ? `<span title="${escHtml(slot.checkpoint_id)}">Ckpt <code>${escHtml(shortId(slot.checkpoint_id, 16))}</code></span>` : ""}
              </div>

              <div class="sigkv-page-split-bar" title="Shared KV pages (${sharedP}p) vs Private decode pages (${privP}p)">
                <div class="sigkv-split-shared" style="width:${sharedPct.toFixed(1)}%"></div>
                <div class="sigkv-split-private" style="width:${privPct.toFixed(1)}%"></div>
              </div>

              <div class="sigkv-slot-actions">
                <button
                  type="button"
                  class="btn btn-xs btn-accent"
                  data-sigkv-open-action="none"
                  data-sigkv-agent="${escHtml(slot.agent_id)}"
                  ${lockedOut ? "disabled" : ""}
                  title="${lockedOut ? "Locked by Sterile Cockpit (thinking_open=false). Click Override to unlock." : "Swap a shared KV page range [page_start..page_end) with a replacement brick mid-decode"}"
                >⇄ Swap Slot</button>
                <button
                  type="button"
                  class="btn btn-xs"
                  data-sigkv-open-action="rewind_to_prompt"
                  data-sigkv-agent="${escHtml(slot.agent_id)}"
                  ${lockedOut ? "disabled" : ""}
                  title="${lockedOut ? "Locked by Sterile Cockpit (thinking_open=false). Click Override to unlock." : "Rewind actively streaming live <think> back to prompt boundary with optional brick/capsule update"}"
                >↶ Rewind Live &lt;think&gt;</button>
                <button
                  type="button"
                  class="btn btn-xs btn-danger"
                  data-sigkv-open-action="splice_pages"
                  data-sigkv-agent="${escHtml(slot.agent_id)}"
                  ${lockedOut ? "disabled" : ""}
                  title="${lockedOut ? "Locked by Sterile Cockpit (thinking_open=false). Click Override to unlock." : "Surgically excise [excise_page_start..excise_page_end) from active thought KV"}"
                >✂ Splice Pages</button>
              </div>

              ${renderConfirmStrip(slot, st)}
            </div>
          `;
        })
        .join("");

      bodyHtml = `<div class="sigkv-slot-list">${rowsHtml}</div>`;
    }

    const recentReceipts = history.slice(-5).reverse();
    const showStandaloneLatest =
      lastReceipt && (!recentReceipts.length || recentReceipts[0].id !== lastReceipt.id);
    const receiptsHtml =
      showStandaloneLatest || recentReceipts.length
        ? `
          <div class="sigkv-history-wrap">
            <div class="sigkv-history-hdr">
              <span>SIGKV Hot-Swap Receipts</span>
              <span class="muted-label">${escHtml(history.length)} recorded</span>
            </div>
            ${showStandaloneLatest ? renderReceiptRow(lastReceipt, true) : ""}
            ${recentReceipts.map((r, idx) => renderReceiptRow(r, !showStandaloneLatest && idx === 0)).join("")}
          </div>
        `
        : "";

    hostEl.innerHTML = `
      <div class="vram-card sigkv-card ${collapsed ? "is-collapsed" : ""}" id="sigkv-console-card">
        <div class="section-hdr sigkv-card-hdr">
          <button type="button" class="sigkv-collapse-btn" id="sigkv-toggle-collapse" aria-expanded="${collapsed ? "false" : "true"}">
            <span class="sigkv-chevron">${collapsed ? "▸" : "▾"}</span>
            <span>Live Decoding Agents (<code>SIGKV</code>)</span>
          </button>
          <span style="display:flex;align-items:center;gap:6px;">
            <span id="sigkv-console-badge" class="${hdrBadgeCls}">${escHtml(hdrBadgeTxt)}</span>
            <button type="button" id="sigkv-btn-refresh" class="btn btn-xs" title="Poll Helios GET /v1/kv/active">↻ Refresh</button>
          </span>
        </div>
        <div class="sigkv-card-body ${collapsed ? "hidden" : ""}">
          ${bodyHtml}
          ${receiptsHtml}
        </div>
      </div>
    `;

    // Bind events
    hostEl.querySelector("#sigkv-toggle-collapse")?.addEventListener("click", () => {
      collapsed = !collapsed;
      render();
    });

    hostEl.querySelector("#sigkv-btn-refresh")?.addEventListener("click", () => {
      refresh();
    });

    hostEl.querySelectorAll("[data-sigkv-unlock]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const aid = btn.dataset.sigkvUnlock;
        if (!aid) return;
        if (sterileUnlocked.has(aid)) {
          sterileUnlocked.delete(aid);
          if (activeForm?.agentId === aid) activeForm = null;
        } else {
          sterileUnlocked.add(aid);
        }
        render();
      });
    });

    hostEl.querySelectorAll("[data-sigkv-open-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.sigkvOpenAction || "none";
        const aid = btn.dataset.sigkvAgent || "";
        const slot = active.find((s) => s.agent_id === aid);
        if (!slot) return;
        const brickOpts = collectBrickOptions(sdk.getState());
        const firstNonT0 = brickOpts.find((o) => o.tier !== "T0") || brickOpts[0] || null;
        actionError = null;
        activeForm = {
          agentId: aid,
          mode,
          replacementBrickId: mode === "none" && firstNonT0 ? firstNonT0.wireId : "",
          customBrickId: "",
          pageStart: mode === "none" && firstNonT0 && firstNonT0.pageStart !== null ? firstNonT0.pageStart : 0,
          pageEnd: mode === "none" && firstNonT0 && firstNonT0.pageEnd !== null ? firstNonT0.pageEnd : 0,
          injectText: "",
          excisePageStart: 0,
          excisePageEnd: Math.max(1, Number(slot.private_pages_count || 1)),
        };
        render();
      });
    });

    const formEl = hostEl.querySelector("[data-sigkv-form]");
    if (formEl && activeForm) {
      formEl.querySelectorAll("[data-sigkv-input]").forEach((inp) => {
        const key = inp.dataset.sigkvInput;
        const syncField = () => {
          if (!activeForm) return;
          if (key === "replacementBrickId") {
            activeForm.replacementBrickId = inp.value || "";
            const opt = inp.selectedOptions?.[0];
            if (opt && opt.dataset.pstart !== "" && opt.dataset.pend !== "") {
              activeForm.pageStart = Number(opt.dataset.pstart);
              activeForm.pageEnd = Number(opt.dataset.pend);
              const psEl = formEl.querySelector('[data-sigkv-input="pageStart"]');
              const peEl = formEl.querySelector('[data-sigkv-input="pageEnd"]');
              if (psEl) psEl.value = String(activeForm.pageStart);
              if (peEl) peEl.value = String(activeForm.pageEnd);
            }
          } else if (key === "customBrickId") {
            activeForm.customBrickId = inp.value;
          } else if (key === "pageStart" || key === "pageEnd" || key === "excisePageStart" || key === "excisePageEnd") {
            activeForm[key] = inp.value === "" ? null : Number(inp.value);
          } else if (key === "injectText") {
            activeForm.injectText = inp.value;
          }
        };
        inp.addEventListener("input", syncField);
        inp.addEventListener("change", syncField);
      });

      formEl.querySelector("[data-sigkv-cancel]")?.addEventListener("click", () => {
        activeForm = null;
        actionError = null;
        render();
      });

      formEl.querySelector("[data-sigkv-submit]")?.addEventListener("click", async () => {
        if (!activeForm || submitting) return;
        const slot = active.find((s) => s.agent_id === activeForm.agentId);
        const isSterile = Boolean(slot && slot.thinking_open === false);
        const effBrick = (activeForm.customBrickId || "").trim() || (activeForm.replacementBrickId || "").trim() || null;
        const payload = {
          confirm_token: sigkvData?.confirm_token || "",
          agent_ids: [activeForm.agentId],
          all: false,
          page_start: activeForm.pageStart !== null && activeForm.pageStart !== "" ? Number(activeForm.pageStart) : 0,
          page_end: activeForm.pageEnd !== null && activeForm.pageEnd !== "" ? Number(activeForm.pageEnd) : 0,
          replacement_brick_id: effBrick,
          inject_text: (activeForm.injectText || "").trim() || null,
          excise_think_mode: activeForm.mode || "none",
          excise_page_start: activeForm.mode === "splice_pages" ? Number(activeForm.excisePageStart ?? 0) : null,
          excise_page_end: activeForm.mode === "splice_pages" ? Number(activeForm.excisePageEnd ?? 1) : null,
          force_sterile_override: isSterile && sterileUnlocked.has(activeForm.agentId),
        };

        const targetAgentId = activeForm.agentId;
        submitting = true;
        actionError = null;
        render();
        try {
          const res = await sdk.sigkv.hotswap(payload);
          lastReceipt = res.receipt || {
            id: `hs_local_${Date.now()}`,
            ok: Boolean(res.ok),
            excise_think_mode: payload.excise_think_mode,
            force_sterile_override: payload.force_sterile_override,
            results: res.results || [],
            total_ms: res.total_ms,
            error: res.error || null,
          };
          if (Array.isArray(res.hotswap_history) && sigkvData) {
            sigkvData = { ...sigkvData, hotswap_history: res.hotswap_history };
          }
          sterileUnlocked.delete(targetAgentId);
          activeForm = null;
          sdk.ui.emitLocal("toast", {
            message: `SIGKV hot-swap completed in ${fmtMs(res.total_ms)}`,
          });
          await refresh();
          if (typeof opts.onAfterHotswap === "function") {
            await opts.onAfterHotswap(res);
          }
        } catch (err) {
          actionError = err?.message || "SIGKV hot-swap failed";
          if (err?.payload?.receipt) {
            lastReceipt = err.payload.receipt;
          }
        } finally {
          submitting = false;
          render();
        }
      });
    }
  }

  async function refresh() {
    if (loading) return sigkvData;
    loading = true;
    fetchError = null;
    if (!sigkvData) render();
    try {
      sigkvData = await sdk.sigkv.active();
      sdk.ui.emitLocal("sigkv_data", sigkvData);
    } catch (err) {
      fetchError = err?.message || "Failed to query SIGKV active slots";
    } finally {
      loading = false;
      render();
    }
    return sigkvData;
  }

  function setData(payload) {
    if (!payload || typeof payload !== "object") return;
    sigkvData = payload;
    fetchError = null;
    render();
  }

  function focus() {
    collapsed = false;
    render();
    const card = hostEl?.querySelector("#sigkv-console-card");
    if (card && typeof card.scrollIntoView === "function") {
      card.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    refresh();
  }

  const unsubLocalData = sdk.ui.onLocal("sigkv_data", (payload) => {
    if (payload && payload !== sigkvData) {
      sigkvData = payload;
      // Do not clobber inline form inputs while the operator is actively editing them
      if (activeForm && !submitting && hostEl && hostEl.contains(document.activeElement)) {
        return;
      }
      render();
    }
  });
  const unsubFocus = sdk.ui.onLocal("sigkv_focus", () => focus());
  const unsubSse = sdk.onEvent("sigkv_hotswap", (receipt) => {
    if (receipt) lastReceipt = receipt;
    refresh();
  });

  render();

  return {
    refresh,
    setData,
    render,
    focus,
    unmount() {
      unsubLocalData();
      unsubFocus();
      unsubSse();
    },
  };
}

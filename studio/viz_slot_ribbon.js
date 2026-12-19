/**
 * Wave 1 · Item #2 — Shared-VRAM Page Reuse & Mid-Bus Blast-Radius Slot Ribbon
 *
 * Upgrades `#context-ribbon` above Chat into a proportional segmented slot bar
 * (`#1 T0 | #2..#k | Hot T2`) with `FRONT 0ms` / `BACK 0ms` mid-bus flash pills,
 * cumulative `Tokens Avoided` pill, paged-out RAM slots, and `KV Inspector` Bar 1
 * shared-VRAM reuse chips.
 */

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTokens(n) {
  const v = Number(n || 0);
  if (!v) return "0";
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return String(Math.round(v));
}

export function resolveContextWindowTokens(st, ribbonData = null) {
  const candidates = [
    ribbonData?.n_ctx,
    ribbonData?.max_model_len,
    st?.adapter?.max_model_len,
    st?.adapter?.n_ctx,
    st?.adapter?.context_window,
    st?.adapter?.capabilities?.max_model_len,
    st?.adapter?.capabilities?.n_ctx,
    st?.runtimeParams?.n_ctx,
    st?.runtimeParams?.max_model_len,
  ];
  for (const raw of candidates) {
    const n = Number(raw);
    if (Number.isFinite(n) && n > 0) return n;
  }
  return null;
}

export function formatContextWindowLabel(nCtx) {
  if (!nCtx || !Number.isFinite(nCtx) || nCtx <= 0) return "196k";
  if (nCtx >= 1_000_000) {
    const m = nCtx / 1_000_000;
    return `${Number.isInteger(m) ? m : m.toFixed(1)}M`;
  }
  if (nCtx >= 1024 && nCtx % 1024 === 0) {
    return `${nCtx / 1024}k`;
  }
  if (nCtx >= 1000) {
    return `${Math.round(nCtx / 1000)}k`;
  }
  return String(Math.round(nCtx));
}

let lastFlashedBusRev = null;
let flashTimerId = null;

/**
 * Render the upgraded `#context-ribbon` with proportional slot segments,
 * `FRONT 0ms` / `BACK 0ms` blast-radius pills, and cumulative `Tokens Avoided` pill.
 */
export function renderSlotRibbon(ribbonEl, st, { onSelectSlot } = {}) {
  if (!ribbonEl || !st) return;

  const ribbonData = st.busSlotRibbon || null;
  const bricks = st.activeBricks || [];
  const lm = st.lastMount || {};
  const sv = st.sharedVramStats || {};
  const mut = ribbonData?.last_mutation || st.lastBusMutation || null;

  const slots = Array.isArray(ribbonData?.slots)
    ? ribbonData.slots
    : bricks.map((b, idx) => ({
        slot_num: idx + 1,
        id: b.id,
        title: b.title || b.id,
        file: b.file,
        tier: b.tier || "T1",
        tokens: Number(b.tokens || 0),
        pages: Number(b.pages || Math.max(1, Math.ceil(Number(b.tokens || 0) / 64))),
        residency: b.residency || "VRAM_ACTIVE",
        status: "cached",
      }));

  const ramSlots = Array.isArray(ribbonData?.ram_warm_slots)
    ? ribbonData.ram_warm_slots
    : (st.vaultBricks || [])
        .filter((v) => v.residency === "RAM_WARM" || v.residency === "NVME_COLD")
        .map((v) => ({
          id: v.id,
          title: v.title || v.id,
          tier: "RAM_WARM",
          tokens: Number(v.tokens || 0),
          residency: v.residency || "RAM_WARM",
          status: "paged_ram",
        }));

  const hasT0 = slots.some((s) => s.tier === "T0");
  const hot = slots.find((s) => s.tier === "T2");
  const parts = [];
  if (hasT0) parts.push("🗺 Anchor");
  parts.push(`${slots.length} Brick${slots.length === 1 ? "" : "s"}`);
  if (hot) parts.push(`🔥 ${hot.title}`);
  const summaryText = slots.length ? parts.join(" · ") : "No bricks mounted · click + on a file or use @path";

  const activeTokSum = slots.reduce((acc, s) => acc + Number(s.tokens || 0), 0);
  const displayToks = Number(ribbonData?.total_tokens || lm.total_tokens || 0) || activeTokSum;
  const composeMs = Number(ribbonData?.compose_ms ?? lm.compose_ms ?? 0);
  const ctxLimitLabel = formatContextWindowLabel(resolveContextWindowTokens(st, ribbonData));
  const metricsText = `${fmtTokens(displayToks)} / ${ctxLimitLabel} · ${composeMs.toFixed(1)}ms`;

  const avoidedToks = Number(ribbonData?.tokens_recompute_avoided ?? sv.tokens_recompute_avoided ?? 0);
  const hasMidFront = mut && Number(mut.front_untouched_tokens ?? mut.front_tokens ?? 0) > 0;
  const hasMidBack = mut && Number(mut.back_untouched_tokens ?? mut.back_tokens ?? 0) > 0;
  const mutRev = mut?.bus_revision ?? null;
  const shouldFlash = Boolean(mutRev !== null && mutRev !== lastFlashedBusRev && (hasMidFront || hasMidBack));
  if (shouldFlash) {
    lastFlashedBusRev = mutRev;
  }

  // Ensure persistent structure inside #context-ribbon while preserving #ribbon-text & #ribbon-metrics
  let topRow = ribbonEl.querySelector(".ribbon-top-row");
  let pillsHost = ribbonEl.querySelector("#ribbon-blast-pills");
  let trackHost = ribbonEl.querySelector("#slot-ribbon-bar");
  if (!topRow || !pillsHost || !trackHost) {
    ribbonEl.innerHTML = `
      <div class="ribbon-top-row" role="button" tabindex="0" aria-label="Open KV Inspector">
        <span class="ribbon-dot" aria-hidden="true"></span>
        <span id="ribbon-text"></span>
        <span id="ribbon-blast-pills" class="ribbon-blast-pills"></span>
        <span id="ribbon-metrics" class="ribbon-metrics"></span>
      </div>
      <div id="slot-ribbon-bar" class="slot-ribbon-bar" role="list" aria-label="Active KV Bus Slot Ribbon"></div>
    `;
    pillsHost = ribbonEl.querySelector("#ribbon-blast-pills");
    trackHost = ribbonEl.querySelector("#slot-ribbon-bar");
  }

  const textEl = ribbonEl.querySelector("#ribbon-text");
  const metricsEl = ribbonEl.querySelector("#ribbon-metrics");
  if (textEl) textEl.textContent = summaryText;
  if (metricsEl) metricsEl.textContent = metricsText;

  // Blast-radius flash pills + cumulative Tokens Avoided pill
  const pillItems = [];
  if (hasMidFront) {
    const fTok = Number(mut.front_untouched_tokens ?? mut.front_tokens ?? 0);
    pillItems.push(
      `<span class="ribbon-pill ribbon-pill-front ${shouldFlash ? "flash" : ""}" title="${esc(`Front untouched slots (${fmtTokens(fTok)} tok) — 0ms recompute`)}">FRONT 0ms</span>`
    );
  }
  if (hasMidBack) {
    const bTok = Number(mut.back_untouched_tokens ?? mut.back_tokens ?? 0);
    pillItems.push(
      `<span class="ribbon-pill ribbon-pill-back ${shouldFlash ? "flash" : ""}" title="${esc(`Back untouched slots (${fmtTokens(bTok)} tok) — 0ms prefill, RoPE shift only`)}">BACK 0ms</span>`
    );
  }
  if (avoidedToks > 0) {
    pillItems.push(
      `<span class="ribbon-pill ribbon-pill-avoided" title="${esc(`Cumulative KV tokens recompute avoided across mounts: ${avoidedToks.toLocaleString()} tok`)}">♻ ${esc(fmtTokens(avoidedToks))} avoided</span>`
    );
  }
  if (pillsHost) {
    pillsHost.innerHTML = pillItems.join("");
    if (shouldFlash) {
      if (flashTimerId) clearTimeout(flashTimerId);
      flashTimerId = setTimeout(() => {
        pillsHost.querySelectorAll(".flash").forEach((el) => el.classList.remove("flash"));
      }, 1800);
    }
  }

  if (!trackHost) return;
  if (!slots.length && !ramSlots.length) {
    trackHost.classList.add("empty");
    trackHost.innerHTML = `<span class="slot-seg-empty" role="listitem">Mount workspace files to visualize proportional GPU KV slots (#1 T0 | #2..#k | Hot T2)</span>`;
    return;
  }

  trackHost.classList.remove("empty");
  const segHtml = [];

  for (const s of slots) {
    const toks = Math.max(1, Number(s.tokens || 0));
    const grow = Math.max(64, toks);
    const tier = String(s.tier || "T1");
    const status = String(s.status || "cached");
    const isHot = tier === "T2";
    const isAnchor = tier === "T0";
    const isW0 = tier === "W0";
    const isPatched = status === "patched";
    const isFront = status === "front_untouched";
    const isBack = status === "back_untouched";

    let cls = "slot-seg-cached";
    if (isPatched) cls = "slot-seg-patched";
    else if (isHot) cls = "slot-seg-hot";
    else if (isAnchor) cls = "slot-seg-t0";
    else if (isW0) cls = "slot-seg-w0";

    const flashCls = shouldFlash && (isFront || isBack || isPatched) ? "slot-flash" : "";
    const shortTitle = isAnchor
      ? "T0"
      : isHot
        ? `Hot T2`
        : isW0
          ? "W0"
          : String(s.title || s.id).replace(/\.[^.]+$/, "").slice(0, 12);
    const statusNote = isPatched
      ? "PATCHED (only slot re-extracted)"
      : isFront
        ? "FRONT UNTOUCHED (0ms)"
        : isBack
          ? "BACK UNTOUCHED (0ms · RoPE shift)"
          : "Cached VRAM (0ms)";
    const tip = `#${s.slot_num} ${s.title} (${tier}) · ${toks.toLocaleString()} tok · ${s.residency} · ${statusNote}`;

    segHtml.push(`
      <button
        type="button"
        class="slot-seg ${cls} ${flashCls}"
        role="listitem"
        style="flex:${grow} 1 46px;"
        data-slot-id="${esc(s.id)}"
        data-slot-file="${esc(s.file || "")}"
        title="${esc(tip)}"
      >
        <span class="slot-seg-idx">#${esc(s.slot_num)}</span>
        <span class="slot-seg-lbl">${esc(shortTitle)}</span>
        <span class="slot-seg-tok">${esc(fmtTokens(toks))}</span>
      </button>
    `);
  }

  for (const r of ramSlots.slice(0, 4)) {
    const toks = Math.max(1, Number(r.tokens || 0));
    const grow = Math.max(48, Math.round(toks * 0.45));
    const shortTitle = String(r.title || r.id).replace(/\.[^.]+$/, "").slice(0, 10);
    const tip = `${r.title} · Paged to ${r.residency} (0 GPU attention tok · ${toks.toLocaleString()}t)`;
    segHtml.push(`
      <span
        class="slot-seg slot-seg-ram"
        role="listitem"
        style="flex:${grow} 1 42px;"
        title="${esc(tip)}"
      >
        <span class="slot-seg-lbl">🧊 ${esc(shortTitle)}</span>
        <span class="slot-seg-tok">${esc(fmtTokens(toks))}</span>
      </span>
    `);
  }

  trackHost.innerHTML = segHtml.join("");

  if (typeof onSelectSlot === "function") {
    trackHost.querySelectorAll("[data-slot-id]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        onSelectSlot({ id: btn.dataset.slotId, file: btn.dataset.slotFile || null });
      });
    });
  }
}

/**
 * Render Shared-VRAM Page Reuse & View Cache Hit chips for KV Inspector Bar 1.
 */
export function renderSharedVramChipsHtml(st) {
  const lm = st?.lastMount || {};
  const sv = st?.sharedVramStats || {};
  const mut = st?.lastBusMutation || null;

  const lastReused = Number(lm.shared_pages_reused ?? sv.last_shared_pages_reused ?? 0);
  const cumReused = Number(sv.cumulative_shared_pages_reused ?? lastReused);
  const lastAlloc = Number(lm.allocated_pages ?? sv.last_allocated_pages ?? 0);
  const cacheHit = Boolean(lm.view_cache_hit ?? sv.last_view_cache_hit ?? false);
  const cacheHitsTotal = Number(sv.view_cache_hits ?? (cacheHit ? 1 : 0));
  const avoided = Number(sv.tokens_recompute_avoided ?? 0);
  const ratio = Number(sv.reuse_ratio_pct ?? 0);

  const mutChip = mut
    ? `<span class="vram-reuse-chip chip-mut" title="Last bus mutation (${esc(mut.action || "mount")})">⚡ ${esc(mut.action || "mount")} · FRONT ${esc(fmtTokens(mut.front_untouched_tokens ?? mut.front_tokens ?? 0))}t · BACK ${esc(fmtTokens(mut.back_untouched_tokens ?? mut.back_tokens ?? 0))}t · ${Number(mut.compose_ms || 0).toFixed(1)}ms</span>`
    : "";

  return `
    <div class="vram-reuse-chips" data-director="shared-vram-chips">
      <span class="vram-reuse-chip ${lastReused > 0 || cumReused > 0 ? "chip-accent" : ""}" title="Physical 64-token KV pages reused zero-copy across mounts">
        ♻ Shared Pages Reused: <strong>${esc(lastReused)}</strong>${cumReused > lastReused ? ` <span class="muted-label">(Σ ${esc(cumReused)}${ratio > 0 ? ` · ${ratio}%` : ""})</span>` : ""}
      </span>
      <span class="vram-reuse-chip" title="Fresh physical KV pages allocated on last mount">
        Allocated Pages: <strong>${esc(lastAlloc)}</strong>
      </span>
      <span class="vram-reuse-chip ${cacheHit ? "chip-hit" : ""}" title="Helios KV view cache hit status on last mount (total hits: ${esc(cacheHitsTotal)})">
        View Cache: <strong>${cacheHit ? "HIT" : "MISS"}</strong>${cacheHitsTotal > 0 ? ` <span class="muted-label">(${esc(cacheHitsTotal)})</span>` : ""}
      </span>
      <span class="vram-reuse-chip ${avoided > 0 ? "chip-accent" : ""}" title="Cumulative tokens saved from redundant prefill">
        Tokens Avoided: <strong>${esc(fmtTokens(avoided))}</strong>
      </span>
      ${mutChip}
    </div>
  `;
}

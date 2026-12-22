/**
 * KVLink Studio Wave 2 (Item #5):
 *  1. 4-Zone Virtual KV Address Ruler (`renderVirtualAddressRuler`) — renders
 *     Zone 0 (T0 Anchor), Zone 1 (Shared Static Pool), Zone 2 (Dynamic / Hot-Patched),
 *     and Zone 3 (Private Ephemeral Tail) with exact `[page_start..page_end)` ranges
 *     and ΔL == 0 padded slab fill % (`used_tokens / (n_pages * page_tokens)`).
 *  2. FreePages / SnapSlots Leak-Watch Conservation Sparkline (`renderConservationSparkline`) —
 *     compact dual inline SVG sparkline inside KV Inspector Bar 1 that shifts color/border
 *     to `--warn` or `--danger` when drift or low-water leak alerts trigger.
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

const ZONE_META = {
  0: { cls: "addr-z0", short: "Z0 · T0 Anchor", mutLabel: "Immutable Shared" },
  1: { cls: "addr-z1", short: "Z1 · Shared Static", mutLabel: "Shared Brick Pool" },
  2: { cls: "addr-z2", short: "Z2 · Dynamic / Patched", mutLabel: "Hot-Patched Slots" },
  3: { cls: "addr-z3", short: "Z3 · Private Tail", mutLabel: "T2 / <think> Tail" },
};

function fmtFillBarHtml(fillPct, zoneCls) {
  const pct = Math.max(0, Math.min(100, Number(fillPct || 0)));
  return `
    <span class="addr-fill-track" title="ΔL==0 slab fill: ${pct.toFixed(1)}% (${(100 - pct).toFixed(1)}% padded slack)">
      <span class="addr-fill-used ${zoneCls}" style="width:${pct.toFixed(1)}%"></span>
    </span>
  `;
}

/** Page ranges a zone really covers. Zones can be split, so first-to-last would claim another zone's pages. */
function zoneRangeText(items) {
  const spans = items
    .filter((it) => Number(it.pages || 0) > 0)
    .map((it) => [Number(it.page_start), Number(it.page_end)])
    .sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const [start, end] of spans) {
    const last = merged[merged.length - 1];
    if (last && start <= last[1]) last[1] = Math.max(last[1], end);
    else merged.push([start, end]);
  }
  return merged.map(([start, end]) => `[${start}..${end})`).join(" + ");
}

function buildFallbackZones(state) {
  const pageTokens = Number(state?.vramMap?.kv_page_tokens || 64) || 64;
  const bricks = Array.isArray(state?.activeBricks) ? state.activeBricks : [];
  const pageMap = state?.brickPageMap || {};
  const buckets = { 0: [], 1: [], 2: [], 3: [] };
  let cursor = 0;

  for (const b of bricks) {
    const pm = pageMap[b.id];
    const tokens = Number(pm?.tokens ?? b.tokens ?? 0);
    const pages = Number(pm?.pages ?? b.pages ?? (tokens > 0 ? Math.ceil(tokens / pageTokens) : 0));
    const pStart = pm?.page_start ?? cursor;
    const pEnd = pm?.page_end ?? pStart + pages;
    cursor = Math.max(cursor, pEnd);
    const slabCap = pages * pageTokens;
    const fillPct = slabCap > 0 ? Math.min(100, (tokens / slabCap) * 100) : 0;
    const slackTok = Math.max(0, slabCap - tokens);
    const tier = String(b.tier || "T1");
    const zIdx =
      tier === "T0" ? 0 : tier === "T2" ? 3 : tier === "T3" || tier === "W0" || Number(b.rev || 1) > 1 ? 2 : 1;
    buckets[zIdx].push({
      id: b.id,
      title: b.title || b.file || b.id,
      tier,
      page_start: pStart,
      page_end: pEnd,
      pages,
      tokens,
      slab_capacity_tokens: slabCap,
      fill_pct: Number(fillPct.toFixed(1)),
      slack_tokens: slackTok,
      slack_pct: Number(Math.max(0, 100 - fillPct).toFixed(1)),
      kind: "brick",
    });
  }

  let running = 0;
  return [0, 1, 2, 3].map((z) => {
    const items = buckets[z];
    const pages = items.reduce((a, it) => a + it.pages, 0);
    const tokens = items.reduce((a, it) => a + it.tokens, 0);
    const slabCap = pages * pageTokens;
    const fillPct = slabCap > 0 ? Math.min(100, (tokens / slabCap) * 100) : 0;
    const pStart = items.length ? Math.min(...items.map((i) => i.page_start)) : running;
    const pEnd = items.length ? Math.max(...items.map((i) => i.page_end)) : running;
    running = Math.max(running, pEnd);
    return {
      zone: z,
      id: `zone${z}`,
      name: ZONE_META[z].short,
      short_label: ZONE_META[z].short,
      mutability: ZONE_META[z].mutLabel,
      page_start: pStart,
      page_end: pEnd,
      pages,
      tokens,
      slab_capacity_tokens: slabCap,
      fill_pct: Number(fillPct.toFixed(1)),
      slack_tokens: Math.max(0, slabCap - tokens),
      slack_pct: Number(Math.max(0, 100 - fillPct).toFixed(1)),
      page_tokens: pageTokens,
      brick_count: items.length,
      items,
    };
  });
}

/**
 * Render the 4-Zone Virtual KV Address Ruler directly above the 64-Token GPU Page Explorer.
 */
export function renderVirtualAddressRuler(hostEl, state, opts = {}) {
  if (!hostEl) return;
  const rawZones =
    Array.isArray(state?.virtualAddressZones) && state.virtualAddressZones.length === 4
      ? state.virtualAddressZones
      : Array.isArray(state?.vramMap?.virtual_address_zones) && state.vramMap.virtual_address_zones.length === 4
        ? state.vramMap.virtual_address_zones
        : buildFallbackZones(state);

  const zones = rawZones;
  const totalPages = zones.reduce((acc, z) => acc + Math.max(0, Number(z.pages || 0)), 0);
  const totalTokens = zones.reduce((acc, z) => acc + Math.max(0, Number(z.tokens || 0)), 0);
  const totalCap = zones.reduce((acc, z) => acc + Math.max(0, Number(z.slab_capacity_tokens || 0)), 0);
  const totalSlack = Math.max(0, totalCap - totalTokens);
  const overallFillPct = totalCap > 0 ? Math.min(100, (totalTokens / totalCap) * 100) : 0;
  const pageTokens = Number(zones[0]?.page_tokens || state?.vramMap?.kv_page_tokens || 64) || 64;

  // Register interactive ruler segments in visual order for hover readout
  const segRegistry = [];
  const registerSeg = (entry) => {
    const idx = segRegistry.length;
    segRegistry.push(entry);
    return idx;
  };

  let trackHtml = "";
  if (totalPages <= 0) {
    trackHtml = `<div class="addr-ruler-empty muted-label">No virtual KV pages allocated yet — mount files &amp; click ⚡ Sync KV to map the 4 address zones.</div>`;
  } else {
    const blocks = [];
    for (const z of zones) {
      const zMeta = ZONE_META[z.zone] || ZONE_META[1];
      const items = Array.isArray(z.items) ? z.items : [];
      if (!items.length || Number(z.pages || 0) <= 0) continue;

      for (const it of items) {
        const pCount = Math.max(0, Number(it.pages || 0));
        if (pCount <= 0) continue;
        const widthPct = (pCount / totalPages) * 100;
        const fillPct = Math.max(0, Math.min(100, Number(it.fill_pct || 0)));
        const slackPct = Math.max(0, Math.min(100, Number(it.slack_pct ?? 100 - fillPct)));
        const idx = registerSeg({
          zone: z.zone,
          zoneName: z.name || zMeta.short,
          mutability: z.mutability || zMeta.mutLabel,
          cls: zMeta.cls,
          id: it.id,
          title: it.title || it.id,
          tier: it.tier,
          pageStart: it.page_start,
          pageEnd: it.page_end,
          pages: pCount,
          tokens: Number(it.tokens || 0),
          slabCap: Number(it.slab_capacity_tokens || pCount * pageTokens),
          fillPct,
          slackPct,
          slackTokens: Number(it.slack_tokens || 0),
          kind: it.kind || "brick",
          synced: it.synced !== false,
        });
        const tip = `${it.title} (${zMeta.short}) · [${it.page_start}..${it.page_end}) (${pCount}p) · ${fmtNum(it.tokens)}/${fmtNum(it.slab_capacity_tokens)}t · ΔL==0 fill ${fillPct.toFixed(1)}% (${slackPct.toFixed(1)}% slack)`;
        blocks.push([Number(it.page_start), `
          <button
            type="button"
            class="addr-ruler-seg ${zMeta.cls} ${it.kind === "decode_tail" ? "is-decode-tail" : ""}"
            style="width:${Math.max(2.2, widthPct).toFixed(2)}%"
            data-addr-seg="${idx}"
            title="${escHtml(tip)}"
          >
            <span class="addr-seg-label">${widthPct >= 9 ? escHtml(`[${it.page_start}..${it.page_end})`) : ""}</span>
            <span class="addr-seg-fill-meter" style="width:${fillPct.toFixed(1)}%"></span>
          </button>
        `]);
      }
    }
    blocks.sort((a, b) => a[0] - b[0]); // address order, not zone order
    trackHtml = `<div class="addr-ruler-track" role="group" aria-label="4-Zone Virtual KV Address Space">${blocks.map((b) => b[1]).join("")}</div>`;
  }

  const zoneCardsHtml = zones
    .map((z) => {
      const zMeta = ZONE_META[z.zone] || ZONE_META[1];
      const pages = Number(z.pages || 0);
      const tokens = Number(z.tokens || 0);
      const fillPct = Number(z.fill_pct || 0);
      const slackPct = Number(z.slack_pct || 0);
      const rangeStr = pages > 0 ? zoneRangeText(z.items || []) || `[${z.page_start}..${z.page_end})` : "empty";
      const idx = registerSeg({
        zone: z.zone,
        zoneName: z.name || zMeta.short,
        mutability: z.mutability || zMeta.mutLabel,
        cls: zMeta.cls,
        id: z.id,
        title: `${z.name || zMeta.short} (${z.brick_count || 0} item${z.brick_count === 1 ? "" : "s"})`,
        tier: zMeta.short,
        pageStart: z.page_start,
        pageEnd: z.page_end,
        rangeText: rangeStr,
        pages,
        tokens,
        slabCap: Number(z.slab_capacity_tokens || pages * pageTokens),
        fillPct,
        slackPct,
        slackTokens: Number(z.slack_tokens || 0),
        kind: "zone",
        synced: true,
      });
      return `
        <div class="addr-zone-card ${zMeta.cls} ${pages === 0 ? "is-empty" : ""}" data-addr-seg="${idx}">
          <div class="addr-zone-top">
            <span class="addr-zone-dot ${zMeta.cls}"></span>
            <strong class="addr-zone-name">${escHtml(zMeta.short)}</strong>
            <span class="addr-zone-range">${escHtml(rangeStr)}</span>
          </div>
          <div class="addr-zone-stats">
            <span>${escHtml(fmtNum(pages))}p · ${escHtml(fmtNum(tokens))}t</span>
            <span class="addr-zone-fill-txt">${pages > 0 ? `${fillPct.toFixed(0)}% fill · ${slackPct.toFixed(0)}% slack` : "0%"}</span>
          </div>
          ${fmtFillBarHtml(fillPct, zMeta.cls)}
        </div>
      `;
    })
    .join("");

  const renderReadoutHtml = (seg) => {
    if (!seg) {
      return `
        <span class="muted-label">Hover any virtual address segment for exact <code>[page_start..page_end)</code>, token count &amp; <code>ΔL == 0</code> padded slab fill %.</span>
      `;
    }
    return `
      <span class="addr-readout-main">
        <span class="addr-zone-dot ${escHtml(seg.cls)}"></span>
        <strong>${escHtml(seg.title)}</strong>
        <span class="badge">${escHtml(seg.rangeText || `[${seg.pageStart}..${seg.pageEnd})`)} · ${escHtml(fmtNum(seg.pages))}p</span>
        <span>${escHtml(fmtNum(seg.tokens))} / ${escHtml(fmtNum(seg.slabCap))}t</span>
      </span>
      <span class="addr-readout-fill">
        <span>ΔL==0 fill <strong>${Number(seg.fillPct || 0).toFixed(1)}%</strong> (${escHtml(fmtNum(seg.slackTokens))}t slack)</span>
        ${fmtFillBarHtml(seg.fillPct, seg.cls)}
      </span>
    `;
  };

  hostEl.innerHTML = `
    <div class="vram-card addr-ruler-card" id="kv-addr-ruler-card">
      <div class="section-hdr">
        <span>4-Zone Virtual KV Address Ruler (<code>ΔL == 0</code> Slab Fill)</span>
        <span style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
          <span class="badge">[0..${escHtml(totalPages)}) · ${escHtml(fmtNum(totalPages))}p (${escHtml(pageTokens)}t/p)</span>
          <span class="badge ${overallFillPct >= 75 ? "badge-emerald" : totalPages > 0 ? "badge-warn" : ""}" title="${escHtml(`${fmtNum(totalTokens)} used tokens / ${fmtNum(totalCap)} slab capacity (${fmtNum(totalSlack)}t padded slack)`)}">
            Fill ${totalPages > 0 ? `${overallFillPct.toFixed(1)}%` : "—"} · Slack ${escHtml(fmtNum(totalSlack))}t
          </span>
        </span>
      </div>
      <div id="addr-ruler-readout" class="hover-readout addr-ruler-readout">${renderReadoutHtml(null)}</div>
      ${trackHtml}
      <div class="addr-zone-grid">${zoneCardsHtml}</div>
    </div>
  `;

  const readoutEl = hostEl.querySelector("#addr-ruler-readout");
  hostEl.querySelectorAll("[data-addr-seg]").forEach((el) => {
    const idx = Number(el.dataset.addrSeg);
    const seg = segRegistry[idx];
    if (!seg) return;
    el.addEventListener("mouseenter", () => {
      if (readoutEl) readoutEl.innerHTML = renderReadoutHtml(seg);
    });
    el.addEventListener("focus", () => {
      if (readoutEl) readoutEl.innerHTML = renderReadoutHtml(seg);
    });
    if (el.tagName === "BUTTON" && seg.kind === "brick" && typeof opts.onSelectBrick === "function") {
      el.addEventListener("click", () => opts.onSelectBrick(seg));
    }
  });
}

function buildNormalizedPoints(values, capacity, W, H, padX, padY) {
  const valid = values
    .map((v, idx) => (v !== null && v !== undefined && Number.isFinite(Number(v)) ? { idx, val: Number(v) } : null))
    .filter(Boolean);
  if (!valid.length) return { points: "", area: "", last: null };

  const capNum = capacity !== null && capacity !== undefined && Number(capacity) > 0 ? Number(capacity) : null;
  let yMin = 0;
  let yMax = capNum !== null ? capNum : Math.max(...valid.map((p) => p.val), 1);
  if (capNum === null) {
    const rawMin = Math.min(...valid.map((p) => p.val));
    const rawMax = Math.max(...valid.map((p) => p.val));
    if (rawMax === rawMin) {
      yMin = Math.max(0, rawMin - 1);
      yMax = rawMax + 1;
    } else {
      const span = rawMax - rawMin;
      yMin = Math.max(0, rawMin - span * 0.15);
      yMax = rawMax + span * 0.15;
    }
  }
  const spanY = Math.max(1e-6, yMax - yMin);
  const n = Math.max(1, values.length);
  const plotW = W - padX * 2;
  const plotH = H - padY * 2;

  const coords = valid.map((p) => {
    const x = n === 1 ? padX + plotW : padX + (p.idx / (n - 1)) * plotW;
    const norm = Math.max(0, Math.min(1, (p.val - yMin) / spanY));
    const y = padY + plotH * (1 - norm);
    return { x, y, val: p.val };
  });

  const ptsStr = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const first = coords[0];
  const last = coords[coords.length - 1];
  const baseY = (padY + plotH).toFixed(1);
  const areaStr =
    coords.length >= 2
      ? `${first.x.toFixed(1)},${baseY} ${ptsStr} ${last.x.toFixed(1)},${baseY}`
      : "";
  return { points: ptsStr, area: areaStr, last, coords };
}

/**
 * Render the dual FreePages / SnapSlots Leak-Watch Conservation Sparkline inside KV Inspector Bar 1.
 */
export function renderConservationSparkline(hostEl, vramMap, state = null) {
  if (!hostEl) return;
  const history = Array.isArray(vramMap?.vram_conservation_history)
    ? vramMap.vram_conservation_history
    : Array.isArray(state?.vramConservationHistory)
      ? state.vramConservationHistory
      : [];
  const statusObj =
    vramMap?.vram_conservation_status ||
    state?.vramConservationStatus ||
    (history.length ? history[history.length - 1] : null) || {
      leak_status: "ok",
      drift_pages: 0,
      free_kv_pages: vramMap?.free_kv_pages ?? null,
      total_kv_pages: vramMap?.total_kv_pages ?? null,
      free_snapshots: vramMap?.free_snapshots ?? vramMap?.snapshot_slots?.free ?? null,
      total_snapshots: vramMap?.snapshot_capacity ?? vramMap?.snapshot_slots?.capacity ?? null,
      sample_count: history.length,
      leak_reason: null,
    };

  const leakStatus = String(statusObj.leak_status || "ok");
  const driftPages = Number(statusObj.drift_pages || 0);
  const statusCls =
    leakStatus === "leak_alert" ? "is-leak-alert" : leakStatus === "watch" ? "is-watch" : "is-ok";
  const badgeCls =
    leakStatus === "leak_alert"
      ? "badge badge-danger"
      : leakStatus === "watch"
        ? "badge badge-warn"
        : "badge badge-emerald";
  const badgeTxt =
    leakStatus === "leak_alert"
      ? `Leak Alert${driftPages > 0 ? ` (-${driftPages}p)` : ""}`
      : leakStatus === "watch"
        ? `Drift Watch${driftPages > 0 ? ` (-${driftPages}p)` : ""}`
        : "Conservation OK";

  const latest = history.length ? history[history.length - 1] : statusObj;
  const freePagesVal = latest?.free_kv_pages ?? vramMap?.free_kv_pages ?? null;
  const totPagesVal = latest?.total_kv_pages ?? vramMap?.total_kv_pages ?? null;
  const freeSnapsVal = latest?.free_snapshots ?? vramMap?.free_snapshots ?? vramMap?.snapshot_slots?.free ?? null;
  const totSnapsVal = latest?.total_snapshots ?? vramMap?.snapshot_capacity ?? vramMap?.snapshot_slots?.capacity ?? null;

  const W = 360;
  const H = 48;
  const padX = 6;
  const padY = 6;

  let svgHtml = "";
  if (!history.length) {
    svgHtml = `
      <div class="conservation-spark-empty muted-label">
        Awaiting live Helios arena <code>FreePages</code> / <code>SnapSlots</code> telemetry samples…
      </div>
    `;
  } else {
    const freeSeries = history.map((s) => s.free_kv_pages);
    const snapSeries = history.map((s) => s.free_snapshots);
    const maxPagesCap = totPagesVal || Math.max(...freeSeries.filter((x) => x !== null && x !== undefined), 1);
    const maxSnapsCap = totSnapsVal || Math.max(...snapSeries.filter((x) => x !== null && x !== undefined), 1);

    const fp = buildNormalizedPoints(freeSeries, maxPagesCap, W, H, padX, padY);
    const sp = buildNormalizedPoints(snapSeries, maxSnapsCap, W, H, padX, padY);

    const fpStroke = leakStatus === "leak_alert" ? "var(--danger)" : leakStatus === "watch" ? "var(--warn)" : "var(--chart-kv)";
    const spStroke = "var(--chart-dec)";

    svgHtml = `
      <svg class="conservation-spark-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="FreePages and SnapSlots conservation sparkline">
        <line x1="${padX}" y1="${padY}" x2="${W - padX}" y2="${padY}" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2 3" />
        <line x1="${padX}" y1="${(H / 2).toFixed(1)}" x2="${W - padX}" y2="${(H / 2).toFixed(1)}" stroke="var(--chart-grid)" stroke-width="0.8" stroke-dasharray="2 3" />
        <line x1="${padX}" y1="${H - padY}" x2="${W - padX}" y2="${H - padY}" stroke="var(--chart-grid)" stroke-width="0.8" />
        ${fp.area ? `<polygon points="${fp.area}" fill="${fpStroke}" fill-opacity="0.12" />` : ""}
        ${fp.coords && fp.coords.length >= 2 ? `<polyline fill="none" stroke="${fpStroke}" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" points="${fp.points}" />` : ""}
        ${fp.last ? `<circle cx="${fp.last.x.toFixed(1)}" cy="${fp.last.y.toFixed(1)}" r="2.6" fill="${fpStroke}" />` : ""}
        ${sp.coords && sp.coords.length >= 2 ? `<polyline fill="none" stroke="${spStroke}" stroke-width="1.5" stroke-dasharray="4 2" stroke-linejoin="round" stroke-linecap="round" points="${sp.points}" />` : ""}
        ${sp.last ? `<circle cx="${sp.last.x.toFixed(1)}" cy="${sp.last.y.toFixed(1)}" r="2.4" fill="${spStroke}" />` : ""}
      </svg>
    `;
  }

  const fpText =
    freePagesVal !== null && freePagesVal !== undefined
      ? `${fmtNum(freePagesVal)}${totPagesVal ? ` / ${fmtNum(totPagesVal)}` : ""}`
      : "Unavailable";
  const spText =
    freeSnapsVal !== null && freeSnapsVal !== undefined
      ? `${fmtNum(freeSnapsVal)}${totSnapsVal ? ` / ${fmtNum(totSnapsVal)}` : ""}`
      : "Unavailable";

  hostEl.innerHTML = `
    <div class="conservation-spark-box ${statusCls}" id="kv-conservation-spark-box" title="${escHtml(statusObj.leak_reason || "VRAM FreePages & SnapshotSlots conservation history (bounded last 60 samples)")}">
      <div class="conservation-spark-hdr">
        <span class="conservation-spark-title">FreePages / SnapSlots Leak-Watch</span>
        <span style="display:flex;align-items:center;gap:5px;">
          <span class="muted-label sigkv-mono">${escHtml(history.length)}/60</span>
          <span id="kv-conservation-status-badge" class="${badgeCls}">${escHtml(badgeTxt)}</span>
        </span>
      </div>
      ${svgHtml}
      <div class="conservation-spark-legend">
        <span class="conservation-leg-item">
          <span class="conservation-swatch is-free"></span>
          <span>FreePages: <strong>${escHtml(fpText)}</strong>${driftPages > 0 ? ` <em class="conservation-drift">(-${escHtml(driftPages)}p)</em>` : ""}</span>
        </span>
        <span class="conservation-leg-item">
          <span class="conservation-swatch is-snaps"></span>
          <span>SnapSlots: <strong>${escHtml(spText)}</strong></span>
        </span>
      </div>
      ${statusObj.leak_reason ? `<div class="conservation-reason">${escHtml(statusObj.leak_reason)}</div>` : ""}
    </div>
  `;
}

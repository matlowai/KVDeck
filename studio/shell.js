/**
 * KVDeck Studio 3-Pane Daily-Driver Shell
 *
 * Hosts:
 *  - Left Rail: Files (guardrail badges + KV tier dots), Lenses/Active Bus/Vault, Threads, Guardrails, MCP/WebMCP
 *  - Center Chat: 1-line Context Ribbon, Shell-Chrome Approval Queue, Undo Breadcrumbs, Streaming Chat w/ @file/-brick//lens
 *  - Right Workbench: Dynamic Skin Loader (trusted module OR sandboxed iframe microfrontend) + Tab Strip
 */

import { createStudioSDK, keptCalls } from "/studio-sdk.js";
import { mountKept, openKept } from "/kept_by_undo.js";
import { openFileActions } from "/forget_file.js";
import { createOscilloscopeController } from "/viz_oscilloscope.js";
import { renderSlotRibbon } from "/viz_slot_ribbon.js";
import { createW0RailController } from "/viz_w0_memory.js";
import { updateSigkvTopbarPill } from "/viz_sigkv_console.js";
import { renderPerfScatterPanel, formatScatterHoverHtml } from "/viz_perf_scatter.js";
import { initVoiceAndWizard } from "/voice_wizard.js";
import { initWebMCPAndCompanionKB } from "/webmcp_bridge.js";
import { createCodingAgentController } from "/viz_coding_agent.js";
import { renderApprovals } from "/v2/modules/approvals.js";
import { renderSwitches } from "/v2/modules/switches_card.js";
import { initTutorials } from "/tutorials.js";
import { initConfigAndReflectionUI } from "/config_reflection_ui.js";
import { initChimeraVoiceUI } from "/chimera_voice_ui.js";
import { initChimeraChatUX } from "/chimera_chat_ux.js";
import { wireWithout, withoutHtml } from "/v2/modules/without_files.js";

const sdk = createStudioSDK();
let oscilloscopeCtrl = null;
let w0RailCtrl = null;
let voiceWizardCtrl = null;
let webmcpBridgeCtrl = null;
let codingAgentCtrl = null;
let tutorialsCtrl = null;
let configReflectionCtrl = null;
let chimeraVoiceCtrl = null;
let chimeraChatUxCtrl = null;

let cachedFiles = [];
let unsavedFiles = []; // files with text that was typed and not saved
let filesLoadedOnce = false;
let expandedDirs = new Set();
let activeFilePath = null;
let mountedSkin = null;
let loadedSkinId = null;
let activeTabId = null;
let activeSkinStyleEl = null;
let unsubSkinOpenTab = null;

// Live Performance Telemetry State
let perfSummary = null;
let perfSnapshot = null;
let perfPopoverOpen = false;
let perfActiveTab = "kvlink"; // "kvlink" | "indexing" | "decode" | "dma"
let perfKvChartMode = "bars"; // "bars" | "scatter"
let perfScatterXAxis = "edit_pos"; // "edit_pos" | "context_size"
let perfActiveBaselineId = null;
let perfLoading = false;

// Wave 2: Live SIGKV Active-Streams Topbar Pill State
let sigkvPollTimer = null;
let sigkvInFlightPoll = false;
let lastSigkvInflightCount = -1;

// UX-4: Snapshots Diff, Fork-Tree Inline Rename & Command Palette State
const openSnapshotDiffs = new Map(); // snapshotId -> diff payload
let editingThreadId = null;
let cmdPaletteOpen = false;
let cmdPaletteQuery = "";
let cmdPaletteItems = [];
let cmdPaletteActiveIdx = 0;
let applyThemeFn = null;

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTokens(n) {
  if (!n) return "0";
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;
}

function fmtTokRate(tps, { withUnit = true } = {}) {
  if (tps === null || tps === undefined || Number.isNaN(Number(tps)) || Number(tps) <= 0) {
    return "—";
  }
  const v = Number(tps);
  const unit = withUnit ? " t/s" : "";
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M${unit}`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k${unit}`;
  return `${Math.round(v)}${unit}`;
}

function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
  const v = Number(ms);
  if (v < 10) return `${v.toFixed(2)}ms`;
  if (v < 1000) return `${v.toFixed(1)}ms`;
  return `${(v / 1000).toFixed(2)}s`;
}

function fmtMbRate(mbs) {
  if (mbs === null || mbs === undefined || Number.isNaN(Number(mbs)) || Number(mbs) <= 0) return "—";
  const v = Number(mbs);
  return v >= 1000 ? `${(v / 1000).toFixed(2)} GB/s` : `${Math.round(v).toLocaleString()} MB/s`;
}

function fmtGbRate(gbs) {
  if (gbs === null || gbs === undefined || Number.isNaN(Number(gbs)) || Number(gbs) <= 0) return "—";
  const v = Number(gbs);
  return v >= 10 ? `${v.toFixed(2)} GB/s` : `${v.toFixed(2)} GB/s`;
}

function fmtBytesMiB(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes)) || Number(bytes) <= 0) return "—";
  const mib = Number(bytes) / (1024 * 1024);
  if (mib >= 1024) return `${(mib / 1024).toFixed(2)} GiB`;
  return `${mib.toFixed(1)} MiB`;
}

// ---------------------------------------------------------------------------
// Topbar Live Performance Monitor Pill + Clickable Telemetry History Popover
// ---------------------------------------------------------------------------

function renderPerfSparkline(spark) {
  const host = $("#perf-pill-spark");
  if (!host) return;
  const vals = Array.isArray(spark?.values) ? spark.values.slice(-12) : [];
  const mode = spark?.mode || "kvlink";
  const color = mode === "decode" ? "var(--chart-dec)" : "var(--chart-kv)";
  const w = 36;
  const h = 14;
  if (!vals.length) {
    // Subtle flat idle baseline ticks
    const idleBars = Array.from({ length: 8 }, (_, i) => {
      const x = 1 + i * 4.4;
      return `<rect x="${x.toFixed(1)}" y="11" width="2.6" height="2" rx="0.8" fill="var(--tier-idle)" />`;
    }).join("");
    host.innerHTML = `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true">${idleBars}</svg>`;
    return;
  }
  const maxVal = Math.max(...vals, 1e-6);
  const count = vals.length;
  const slotW = w / Math.max(count, 1);
  const barW = Math.max(1.8, Math.min(3.0, slotW - 1.0));
  const bars = vals
    .map((v, i) => {
      const bh = Math.max(2, Math.round((Math.max(0, Number(v) || 0) / maxVal) * (h - 2)));
      const x = w - (count - i) * slotW + (slotW - barW) / 2;
      const y = h - bh;
      const opacity = i === count - 1 ? "1" : (0.45 + 0.45 * ((i + 1) / count)).toFixed(2);
      return `<rect x="${x.toFixed(1)}" y="${y}" width="${barW.toFixed(1)}" height="${bh}" rx="0.8" fill="${color}" fill-opacity="${opacity}" />`;
    })
    .join("");
  host.innerHTML = `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true">${bars}</svg>`;
}

function renderPerfPill(summary) {
  const s = summary || perfSummary;
  const btn = $("#perf-meter-btn");
  if (!btn) return;
  btn.classList.toggle("open", perfPopoverOpen);
  btn.setAttribute("aria-expanded", perfPopoverOpen ? "true" : "false");

  renderPerfSparkline(s?.sparkline);

  const kvEl = $("#perf-pill-kv");
  const decEl = $("#perf-pill-dec");
  const infWrap = $("#perf-pill-inflight");
  const infNum = $("#perf-pill-inf-num");

  const kvTps = s?.last_kvlink?.link_tok_per_sec ?? null;
  if (kvEl) {
    kvEl.textContent = `⚡ ${fmtTokRate(kvTps, { withUnit: false })}`;
  }

  const isLive = Boolean(s?.aggregate_live);
  const decVal = isLive
    ? s?.decode_aggregate_tps
    : (s?.decode_avg_individual_tps ?? s?.decode_last_tps ?? null);
  if (decEl) {
    decEl.textContent = `💬 ${fmtTokRate(decVal, { withUnit: true })}`;
    decEl.classList.toggle("live", isLive);
  }

  const infStudio = Number(s?.inflight_studio || 0);
  const infEngine = s?.inflight_engine !== null && s?.inflight_engine !== undefined ? Number(s.inflight_engine) : 0;
  const activeCount = Math.max(infStudio, infEngine);
  if (infNum) infNum.textContent = String(activeCount);
  if (infWrap) infWrap.classList.toggle("active", activeCount >= 1);

  const kvTip = s?.last_kvlink
    ? `KVDeck ${fmtTokRate(s.last_kvlink.link_tok_per_sec)} (${fmtMs(s.last_kvlink.compose_ms)})`
    : "KVDeck idle";
  const decTip = decVal ? `Decode ${fmtTokRate(decVal)}${isLive ? " LIVE" : " avg"}` : "Decode idle";
  btn.title = `${kvTip} · ${decTip} · ${activeCount} in-flight — click for telemetry history & charts`;
}

function formatPerfHoverHtml(tab, item) {
  if (!item) {
    if (tab === "kvlink") return `<span class="muted-label">Hover any bar for exact bus rev, tokens, compose ms &amp; M tok/s.</span>`;
    if (tab === "indexing") return `<span class="muted-label">Hover any bar for exact brick file, tokens, prefill ms &amp; tok/s (cache hits excluded).</span>`;
    if (tab === "decode") return `<span class="muted-label">Hover any bar for exact turn decode tok/s, TTFT ms, tokens &amp; max_tokens ceiling.</span>`;
    return `<span class="muted-label">Hover any bar for exact DMA direction, MB, elapsed ms &amp; MB/s.</span>`;
  }
  const prov = `<span class="badge">[${esc(item.provenance || "measured")}]</span>`;
  if (tab === "kvlink") {
    const bwPart = item.effective_gb_per_s ? ` · ${fmtGbRate(item.effective_gb_per_s)}` : "";
    const mibPart = item.bytes_moved ? ` · ${fmtBytesMiB(item.bytes_moved)}` : "";
    const ioPart = item.io_mode ? ` <span class="badge">${esc(item.io_mode)}</span>` : "";
    return `
      <span><strong>Bus rev ${esc(item.rev)}</strong> · ${esc(item.n_bricks)} brick(s) · ${esc(Number(item.total_tokens || 0).toLocaleString())} tok${esc(mibPart)}${ioPart}</span>
      <span><strong>${esc(fmtTokRate(item.link_tok_per_sec))} placed</strong> · ${esc(fmtMs(item.compose_ms))}${esc(bwPart)} ${prov}</span>
    `;
  }
  if (tab === "indexing") {
    const kBadge = item.kind === "patch" ? `<span class="badge badge-cat-patch">PATCH</span>` : `<span class="badge badge-cat-indexing">EXTRACT</span>`;
    return `
      <span>${kBadge} <strong>${esc(item.label)}</strong> · ${esc(Number(item.n_tokens || 0).toLocaleString())} tok (${esc(item.n_pages)}p)</span>
      <span><strong>${esc(fmtTokRate(item.tok_per_sec))}</strong> · ${esc(fmtMs(item.elapsed_ms))} ${prov}</span>
    `;
  }
  if (tab === "decode") {
    return `
      <span><strong>${esc(item.turn_id)}</strong> · ${esc(Number(item.completion_tokens || 0).toLocaleString())} / ${esc(fmtTokens(item.max_tokens || 65536))} max</span>
      <span><strong>${esc(fmtTokRate(item.decode_tps))}</strong> · TTFT ${esc(fmtMs(item.ttft_ms))} · peak ${esc(item.inflight_peak || 1)} req</span>
    `;
  }
  const dmaIo = item.io_mode ? ` <span class="badge">${esc(item.io_mode)}</span>` : "";
  const dmaRate = item.gb_per_sec ? fmtGbRate(item.gb_per_sec) : fmtMbRate(item.mb_per_sec);
  return `
    <span><strong>${esc(item.action)}</strong> · ${esc(item.label)} (${esc(item.n_bricks)}b)${dmaIo}</span>
    <span><strong>${esc(dmaRate)}</strong> · ${esc(Number(item.mb || 0).toFixed(2))} MiB in ${esc(fmtMs(item.elapsed_ms))} ${prov}</span>
  `;
}

function buildPerfChartSvg(tab, items, summary) {
  if (!items.length) {
    const emptyMsgs = {
      kvlink: "No KVDeck bus mounts recorded yet. Mount a file or click ⚡ Sync KV.",
      indexing: "No cold extractions or Hot T2 patches yet (cache hits are excluded).",
      decode: "No completed chat turns yet. Send a prompt to measure Decode & TTFT.",
      dma: "No VRAM↔RAM or VRAM↔NVMe DMA transfers recorded yet.",
    };
    return `<div class="perf-chart-empty">${esc(emptyMsgs[tab] || "No telemetry samples yet.")}</div>`;
  }

  const recent = items.slice(-24);
  const W = 620;
  const H = 156;
  const padL = 56;
  const padR = tab === "kvlink" ? 44 : 14;
  const padT = 14;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const getVal = (it) => {
    if (tab === "kvlink") return Number(it.link_tok_per_sec || 0);
    if (tab === "indexing") return Number(it.tok_per_sec || 0);
    if (tab === "decode") return Number(it.decode_tps || 0);
    return Number(it.mb_per_sec || 0);
  };

  const fmtAxis = (v) => {
    if (tab === "dma") return v >= 1000 ? `${(v / 1000).toFixed(1)}G` : `${Math.round(v)}M`;
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
    if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
    return `${Math.round(v)}`;
  };

  const vals = recent.map(getVal);
  const avgLineVal = tab === "decode" ? Number(summary?.decode_avg_individual_tps || 0) : 0;
  const rawMax = Math.max(...vals, avgLineVal, 1);
  const yMax = rawMax * 1.15;

  // Horizontal gridlines + Y ticks
  const gridLines = [0, 0.5, 1.0].map((frac) => {
    const y = padT + plotH * (1 - frac);
    const lbl = fmtAxis(yMax * frac);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--chart-grid)" stroke-width="1" stroke-dasharray="${frac === 0 ? "" : "2 3"}" />
      <text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--chart-label)" font-size="10" font-family="var(--font-mono)">${esc(lbl)}</text>
    `;
  }).join("");

  const n = recent.length;
  const slotW = plotW / Math.max(n, 1);
  const barW = Math.max(6, Math.min(26, slotW * 0.68));

  const barColor = (it) => {
    if (tab === "kvlink") return "var(--chart-kv)";
    if (tab === "indexing") return it.kind === "patch" ? "var(--chart-patch)" : "var(--chart-idx)";
    if (tab === "decode") return "var(--chart-dec)";
    if (it.action === "reload") return "var(--chart-dec)";
    if (it.action === "offload_nvme") return "var(--chart-patch)";
    return "var(--chart-dma)";
  };

  const bars = recent
    .map((it, idx) => {
      const v = getVal(it);
      const bh = Math.max(2, (v / yMax) * plotH);
      const x = padL + idx * slotW + (slotW - barW) / 2;
      const y = padT + plotH - bh;
      const cx = padL + idx * slotW + slotW / 2;
      const fill = barColor(it);
      const showLabel = n <= 12 || idx === 0 || idx === n - 1 || idx % Math.ceil(n / 6) === 0;
      const xLbl = tab === "kvlink" ? `r${it.rev}` : `#${idx + 1}`;
      return `
        <g class="perf-bar-hit" data-perf-idx="${idx}">
          <rect x="${(padL + idx * slotW).toFixed(1)}" y="${padT}" width="${slotW.toFixed(1)}" height="${plotH}" fill="transparent" />
          <rect class="perf-bar-rect" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${fill}" fill-opacity="0.86" />
          ${showLabel ? `<text x="${cx.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="var(--chart-label)" font-size="9.5" font-family="var(--font-mono)">${esc(xLbl)}</text>` : ""}
        </g>
      `;
    })
    .join("");

  // Optional KVDeck compose_ms line overlay on right axis
  let overlaySvg = "";
  if (tab === "kvlink" && recent.length >= 1) {
    const msVals = recent.map((it) => Number(it.compose_ms || 0));
    const msMax = Math.max(...msVals, 0.5) * 1.2;
    const pts = recent.map((it, idx) => {
      const cx = padL + idx * slotW + slotW / 2;
      const py = padT + plotH - (Number(it.compose_ms || 0) / msMax) * plotH;
      return `${cx.toFixed(1)},${py.toFixed(1)}`;
    });
    const dots = recent
      .map((it, idx) => {
        const cx = padL + idx * slotW + slotW / 2;
        const py = padT + plotH - (Number(it.compose_ms || 0) / msMax) * plotH;
        return `<circle cx="${cx.toFixed(1)}" cy="${py.toFixed(1)}" r="2.6" fill="var(--chart-patch)" stroke="var(--bg)" stroke-width="1" pointer-events="none" />`;
      })
      .join("");
    overlaySvg = `
      ${recent.length >= 2 ? `<polyline fill="none" stroke="var(--chart-patch)" stroke-width="1.5" stroke-dasharray="3 2" points="${pts.join(" ")}" pointer-events="none" />` : ""}
      ${dots}
      <text x="${W - 4}" y="${padT + 4}" text-anchor="end" fill="var(--chart-patch)" font-size="9.5" font-family="var(--font-mono)">${esc(fmtMs(msMax))}</text>
      <text x="${W - 4}" y="${padT + plotH + 3}" text-anchor="end" fill="var(--chart-patch)" font-size="9.5" font-family="var(--font-mono)">0ms</text>
    `;
  }

  // Horizontal dashed Individual Avg reference line on Decode tab
  if (tab === "decode" && avgLineVal > 0) {
    const ay = padT + plotH - (avgLineVal / yMax) * plotH;
    overlaySvg = `
      <line x1="${padL}" y1="${ay.toFixed(1)}" x2="${W - padR}" y2="${ay.toFixed(1)}" stroke="var(--accent)" stroke-width="1.4" stroke-dasharray="5 3" pointer-events="none" />
      <rect x="${W - padR - 92}" y="${Math.max(padT, ay - 14).toFixed(1)}" width="90" height="14" rx="3" fill="var(--chart-badge-bg)" fill-opacity="0.92" stroke="var(--accent)" stroke-opacity="0.55" pointer-events="none" />
      <text x="${W - padR - 47}" y="${(Math.max(padT, ay - 14) + 10).toFixed(1)}" text-anchor="middle" fill="var(--accent)" font-size="9.5" font-family="var(--font-mono)" pointer-events="none">avg ${esc(Math.round(avgLineVal))} t/s</text>
    `;
  }

  return `<svg class="perf-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Performance chart">${gridLines}${bars}${overlaySvg}</svg>`;
}

function renderPerfRecentRows(recent) {
  const rows = (recent || []).slice(-15).reverse();
  if (!rows.length) {
    return `<div class="muted-label" style="padding:12px;text-align:center;">No tasks recorded yet. Mount bricks, save with Ctrl+S, offload/reload, or send a chat turn.</div>`;
  }
  const body = rows
    .map((r) => {
      let badgeCls = "badge-cat-kvlink";
      let badgeTxt = "KVLINK";
      let sizeTxt = "—";
      let durTxt = "—";
      let rateTxt = "—";
      let lbl = r.label || r.brick_id || r.turn_id || "—";

      if (r.category === "kvlink") {
        badgeCls = "badge-cat-kvlink";
        badgeTxt = "KVLINK";
        sizeTxt = `${fmtTokens(r.total_tokens)} tok`;
        durTxt = fmtMs(r.compose_ms);
        rateTxt = fmtTokRate(r.link_tok_per_sec);
      } else if (r.category === "indexing") {
        if (r.cached) {
          badgeCls = "badge-cat-cache";
          badgeTxt = "CACHE";
          rateTxt = "cache hit";
        } else if (r.kind === "patch") {
          badgeCls = "badge-cat-patch";
          badgeTxt = "PATCH";
          rateTxt = fmtTokRate(r.tok_per_sec);
        } else {
          badgeCls = "badge-cat-indexing";
          badgeTxt = "INDEX";
          rateTxt = fmtTokRate(r.tok_per_sec);
        }
        sizeTxt = `${fmtTokens(r.n_tokens)} tok`;
        durTxt = fmtMs(r.elapsed_ms);
      } else if (r.category === "decode") {
        badgeCls = "badge-cat-decode";
        badgeTxt = "DECODE";
        sizeTxt = `${fmtTokens(r.completion_tokens)} tok`;
        durTxt = fmtMs(r.elapsed_ms);
        rateTxt = fmtTokRate(r.decode_tps);
      } else if (r.category === "dma") {
        badgeCls = "badge-cat-dma";
        badgeTxt = r.action === "reload" ? "RELOAD" : (r.action === "offload_nvme" ? "NVME" : "RAM");
        sizeTxt = `${Number(r.mb || 0).toFixed(1)} MB`;
        durTxt = fmtMs(r.elapsed_ms);
        rateTxt = fmtMbRate(r.mb_per_sec);
      }

      return `
        <tr>
          <td><span class="badge ${badgeCls}">${esc(badgeTxt)}</span></td>
          <td class="perf-td-label" title="${esc(lbl)}">${esc(lbl)}</td>
          <td class="perf-td-right">${esc(sizeTxt)}</td>
          <td class="perf-td-right">${esc(durTxt)}</td>
          <td class="perf-td-rate">${esc(rateTxt)}</td>
        </tr>
      `;
    })
    .join("");

  return `
    <table class="perf-history-table">
      <thead>
        <tr>
          <th>Kind</th>
          <th>Task / Target</th>
          <th class="perf-th-right">Size</th>
          <th class="perf-th-right">Duration</th>
          <th class="perf-th-right">Throughput</th>
        </tr>
      </thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

function renderPerfWaterfallPanel(snap) {
  const s = snap?.summary || {};
  const lk = s.last_kvlink || null;
  const baselines = Array.isArray(snap?.baselines) ? snap.baselines : [];
  const kvb3 = snap?.kvb3_contract || null;

  // Live session waterfall block (shown if at least one live bus mount happened)
  let liveHtml = "";
  if (lk) {
    const wf = lk.waterfall || {};
    const liveSegs = [];
    if (wf.read_ms > 0) liveSegs.push({ cls: "wf-seg-read", label: "Read", ms: wf.read_ms });
    if (wf.verify_ms > 0) liveSegs.push({ cls: "wf-seg-verify", label: "Verify CRC", ms: wf.verify_ms });
    if (wf.upload_ms > 0) liveSegs.push({ cls: "wf-seg-upload", label: "PCIe Upload", ms: wf.upload_ms });
    if (wf.rope_shift_ms > 0) liveSegs.push({ cls: "wf-seg-rope", label: "RoPE Shift", ms: wf.rope_shift_ms });
    if (wf.deltanet_ms > 0) liveSegs.push({ cls: "wf-seg-delta", label: "DeltaNet", ms: wf.deltanet_ms });
    if (wf.overhead_ms > 0) liveSegs.push({ cls: "wf-seg-other", label: "Compose", ms: wf.overhead_ms });
    if (wf.query_tail_ms > 0) liveSegs.push({ cls: "wf-seg-tail", label: "Query Tail", ms: wf.query_tail_ms });
    if (!liveSegs.length) {
      liveSegs.push({ cls: "wf-seg-upload", label: "Link / Compose", ms: Number(lk.compose_ms || 0) });
    }
    const totMs = Math.max(liveSegs.reduce((acc, x) => acc + Number(x.ms || 0), 0), 0.001);
    const barSegs = liveSegs
      .map((seg) => {
        const pct = Math.max(2, (Number(seg.ms) / totMs) * 100);
        return `<div class="wf-seg ${seg.cls}" style="width:${pct.toFixed(2)}%" title="${esc(`${seg.label}: ${fmtMs(seg.ms)}`)}"></div>`;
      })
      .join("");
    const legHtml = liveSegs
      .map((seg) => `<span class="wf-leg-item"><span class="wf-swatch ${seg.cls}"></span>${esc(seg.label)} ${esc(fmtMs(seg.ms))}</span>`)
      .join("");

    liveHtml = `
      <div class="wf-block">
        <div class="wf-block-hdr">
          <span><strong>Live Session Mount</strong> · rev ${esc(lk.rev)} (${esc(lk.n_bricks)}b · ${esc(fmtTokens(lk.total_tokens))} tok)</span>
          <span style="display:flex;gap:4px;align-items:center;flex-wrap:wrap;">
            ${lk.io_mode ? `<span class="badge">${esc(lk.io_mode)}</span>` : ""}
            ${lk.brick_format ? `<span class="badge">${esc(lk.brick_format)}</span>` : ""}
            <span class="badge badge-emerald">[live ${esc(lk.provenance || "measured")}]</span>
          </span>
        </div>
        <div class="wf-bar-track">${barSegs}</div>
        <div class="wf-legend">${legHtml}</div>
        <div class="wf-meta-row">
          <span>Placed: <strong>${esc(fmtTokRate(lk.link_tok_per_sec))}</strong></span>
          <span>Bytes: <strong>${esc(fmtBytesMiB(lk.bytes_moved))}</strong></span>
          <span>BW: <strong>${esc(fmtGbRate(lk.effective_gb_per_s))}</strong></span>
          <span>Compose: <strong>${esc(fmtMs(lk.compose_ms))}</strong></span>
        </div>
      </div>
    `;
  }

  // Committed receipt baselines (parsed directly from experiments/results/*.json; zero fake fallbacks)
  let baseHtml = "";
  if (baselines.length) {
    if (!perfActiveBaselineId || !baselines.some((b) => b.id === perfActiveBaselineId)) {
      perfActiveBaselineId = baselines[0].id;
    }
    const active = baselines.find((b) => b.id === perfActiveBaselineId) || baselines[0];
    const tabs = baselines
      .map((b) => {
        const shortLbl =
          b.id === "swebench_v2_ttft"
            ? "SWE-bench 12 TTFT"
            : b.id === "phase4_q8"
              ? "PCIe Q8_0 (479 MiB)"
              : b.id === "phase4_f16"
                ? "PCIe FP16 (878 MiB)"
                : b.id === "phase0_kvb3_io"
                  ? "KVB3 O_DIRECT (22.75 GB/s)"
                  : b.id === "exp_f3_canon_primer"
                    ? `Exp F3 Primer (${b.canon_passed}/${b.n_tasks} ${b.go ? "GO" : "NO-GO"})`
                    : b.title;
        return `<button class="wf-pill-btn ${b.id === active.id ? "active" : ""}" data-wf-baseline="${esc(b.id)}">${esc(shortLbl)}</button>`;
      })
      .join("");

    let bodyHtml = "";
    if (active.kind === "ttft_comparison") {
      const wf = active.waterfall || {};
      const baseTot = Math.max(Number(wf.baseline_ttft_ms || 1), 1);
      const basePrePct = (Number(wf.baseline_prefill_ms || 0) / baseTot) * 100;
      const baseTailPct = Math.max(1.5, (Number(wf.baseline_tail_ms || 0) / baseTot) * 100);
      const kvlLinkPct = Math.max(2.2, (Number(wf.compose_ms || 0) / baseTot) * 100);
      const kvlTailPct = Math.max(2.2, (Number(wf.query_tail_ms || 0) / baseTot) * 100);

      bodyHtml = `
        <div class="wf-compare-rows">
          <div class="wf-compare-row">
            <div class="wf-compare-lbl">
              <span>Native Prefill</span>
              <span class="wf-compare-val">${esc(fmtMs(wf.baseline_ttft_ms))} TTFT</span>
            </div>
            <div class="wf-bar-track">
              <div class="wf-seg wf-seg-prefill" style="width:${basePrePct.toFixed(2)}%" title="Full Prefill: ${esc(fmtMs(wf.baseline_prefill_ms))}"></div>
              <div class="wf-seg wf-seg-tail" style="width:${baseTailPct.toFixed(2)}%" title="Query Tail: ${esc(fmtMs(wf.baseline_tail_ms))}"></div>
            </div>
          </div>
          <div class="wf-compare-row">
            <div class="wf-compare-lbl">
              <span>KVDeck Open Daemon</span>
              <span class="wf-compare-val wf-highlight">${esc(fmtMs(wf.ttft_ms))} TTFT · ${esc(active.ttft_speedup)}×</span>
            </div>
            <div class="wf-bar-track">
              <div class="wf-seg wf-seg-upload" style="width:${kvlLinkPct.toFixed(2)}%" title="Link (Upload + RoPE): ${esc(fmtMs(wf.compose_ms))}"></div>
              <div class="wf-seg wf-seg-tail" style="width:${kvlTailPct.toFixed(2)}%" title="Query Tail: ${esc(fmtMs(wf.query_tail_ms))}"></div>
            </div>
          </div>
        </div>
        <div class="wf-legend">
          <span class="wf-leg-item"><span class="wf-swatch wf-seg-prefill"></span>Native Prefill ${esc(fmtMs(wf.baseline_prefill_ms))}</span>
          <span class="wf-leg-item"><span class="wf-swatch wf-seg-upload"></span>Link + RoPE ${esc(fmtMs(wf.compose_ms))}</span>
          <span class="wf-leg-item"><span class="wf-swatch wf-seg-tail"></span>Query Tail ${esc(fmtMs(wf.query_tail_ms))}</span>
        </div>
        <div class="wf-meta-row">
          <span>Placed: <strong>${esc(fmtTokRate(active.context_placed_per_s))}</strong></span>
          <span>Parity: <strong>${esc(active.passed)}/${esc(active.n_tasks)}</strong></span>
          <span>Cutoffs: <strong>${esc(active.cutoffs)}</strong></span>
          <span>MaxGen: <strong>${esc(Number(active.max_gen || 0).toLocaleString())}</strong></span>
        </div>
      `;
    } else if (active.kind === "kvb3_io_comparison") {
      const wf = active.waterfall || {};
      const maxMs = Math.max(Number(wf.baseline_cold_ms || 1), 1);
      const slabPct = Math.max(2.5, (Number(wf.slab_warm_ms || 0) / maxMs) * 100);
      const crcReadPct = Math.max(2.0, (Number(wf.odirect_crc_read_ms || 0) / maxMs) * 100);
      const crcVerPct = Math.max(1.5, (Number(wf.odirect_crc_verify_ms || 0) / maxMs) * 100);
      const rawPct = Math.max(2.2, (Number(wf.odirect_raw_total_ms || 0) / maxMs) * 100);
      bodyHtml = `
        <div class="wf-compare-rows">
          <div class="wf-compare-row">
            <div class="wf-compare-lbl">
              <span>KVB1 Buffered Cold (2 GiB)</span>
              <span class="wf-compare-val">${esc(fmtMs(wf.baseline_cold_ms))} · ${esc(fmtGbRate(active.cold_baseline_gb_per_s))}</span>
            </div>
            <div class="wf-bar-track">
              <div class="wf-seg wf-seg-prefill" style="width:100%" title="KVB1 ifstream+resize cold: ${esc(fmtMs(wf.baseline_cold_ms))}"></div>
            </div>
          </div>
          <div class="wf-compare-row">
            <div class="wf-compare-lbl">
              <span>KVB1 Reused Slab Warm</span>
              <span class="wf-compare-val">${esc(fmtMs(wf.slab_warm_ms))} · ${esc(fmtGbRate(active.slab_warm_gb_per_s))} (${esc(active.speedup_slab_warm)}× warm)</span>
            </div>
            <div class="wf-bar-track">
              <div class="wf-seg wf-seg-read" style="width:${slabPct.toFixed(2)}%" title="Reused aligned slab warm: ${esc(fmtMs(wf.slab_warm_ms))}"></div>
            </div>
          </div>
          <div class="wf-compare-row">
            <div class="wf-compare-lbl">
              <span>KVB3 O_DIRECT + SSE4.2 CRC32C Cold</span>
              <span class="wf-compare-val wf-highlight">${esc(fmtMs(wf.odirect_crc_total_ms))} · ${esc(fmtGbRate(active.odirect_crc_gb_per_s))} (${esc(active.speedup_crc_cold)}×)</span>
            </div>
            <div class="wf-bar-track">
              <div class="wf-seg wf-seg-upload" style="width:${crcReadPct.toFixed(2)}%" title="O_DIRECT NVMe Read: ${esc(fmtMs(wf.odirect_crc_read_ms))}"></div>
              <div class="wf-seg wf-seg-verify" style="width:${crcVerPct.toFixed(2)}%" title="SSE4.2 CRC32C Verify: ${esc(fmtMs(wf.odirect_crc_verify_ms))}"></div>
            </div>
          </div>
          <div class="wf-compare-row">
            <div class="wf-compare-lbl">
              <span>KVB3 O_DIRECT Parallel Cold (4T)</span>
              <span class="wf-compare-val wf-highlight">${esc(fmtMs(wf.odirect_raw_total_ms))} · ${esc(fmtGbRate(active.odirect_raw_gb_per_s))} (${esc(active.speedup_odirect_cold)}×)</span>
            </div>
            <div class="wf-bar-track">
              <div class="wf-seg wf-seg-tail" style="width:${rawPct.toFixed(2)}%" title="O_DIRECT parallel pread: ${esc(fmtMs(wf.odirect_raw_total_ms))}"></div>
            </div>
          </div>
        </div>
        <div class="wf-legend">
          <span class="wf-leg-item"><span class="wf-swatch wf-seg-prefill"></span>KVB1 Cold ${esc(fmtMs(wf.baseline_cold_ms))}</span>
          <span class="wf-leg-item"><span class="wf-swatch wf-seg-upload"></span>O_DIRECT Read ${esc(fmtMs(wf.odirect_crc_read_ms))}</span>
          <span class="wf-leg-item"><span class="wf-swatch wf-seg-verify"></span>CRC32C Verify ${esc(fmtMs(wf.odirect_crc_verify_ms))}</span>
          <span class="wf-leg-item"><span class="wf-swatch wf-seg-tail"></span>O_DIRECT 4T ${esc(fmtMs(wf.odirect_raw_total_ms))}</span>
        </div>
        <div class="wf-meta-row">
          <span>Size: <strong>${esc(fmtBytesMiB(active.bytes_moved))}</strong> (157.7k tok)</span>
          <span>O_DIRECT: <strong>${esc(fmtGbRate(active.odirect_raw_gb_per_s))}</strong></span>
          <span>+CRC32C: <strong>${esc(fmtGbRate(active.odirect_crc_gb_per_s))}</strong></span>
          <span>Cold Speedup: <strong>${esc(active.speedup_odirect_cold)}×</strong></span>
        </div>
      `;
    } else if (active.kind === "exp_f3_gate") {
      const arms = Array.isArray(active.arms) ? active.arms : [];
      const armRows = arms
        .map((a) => {
          const pct = Math.max(a.passed > 0 ? 6 : 2, Number(a.pass_rate_pct || 0));
          const segCls =
            a.id === "arm2_canon_stripped_postmap"
              ? "wf-seg-tail"
              : a.id === "arm1_native_stripped"
                ? "wf-seg-upload"
                : a.id === "arm4_neg_wrong_lib"
                  ? "wf-seg-prefill"
                  : "wf-seg-read";
          const hi = a.id === "arm2_canon_stripped_postmap" || a.id === "arm1_native_stripped";
          return `
            <div class="wf-compare-row">
              <div class="wf-compare-lbl">
                <span>${esc(a.label)}</span>
                <span class="wf-compare-val ${hi ? "wf-highlight" : ""}">${esc(a.passed)}/${esc(a.n)} (${esc(a.pass_rate_pct)}%) · ${esc(Math.round(a.mean_gen || 0).toLocaleString())}t · ${esc(a.cutoffs)} cut</span>
              </div>
              <div class="wf-bar-track">
                <div class="wf-seg ${segCls}" style="width:${pct.toFixed(1)}%" title="${esc(`${a.label}: ${a.passed}/${a.n} Pass@1, MeanGen=${a.mean_gen}, KL=${a.mean_kl}`)}"></div>
              </div>
            </div>
          `;
        })
        .join("");
      bodyHtml = `
        <div class="wf-compare-rows">${armRows}</div>
        <div class="wf-meta-row">
          <span>Verdict: <strong>${esc(active.verdict)}</strong></span>
          <span>Canon+Stripped: <strong>${esc(active.canon_passed)}/${esc(active.n_tasks)}</strong></span>
          <span>MeanGen Δ: <strong>${Number(active.meangen_delta_pct || 0).toFixed(1)}%</strong></span>
          <span>Wrong-Lib: <strong>${esc(active.wrong_lib_passed)}/${esc(active.n_tasks)}</strong></span>
        </div>
      `;
    } else {
      const wf = active.waterfall || {};
      const segs = [
        { cls: "wf-seg-upload", label: "PCIe Upload", ms: wf.upload_ms || 0 },
        { cls: "wf-seg-rope", label: "RoPE Shift", ms: wf.rope_shift_ms || 0 },
        { cls: "wf-seg-delta", label: "DeltaNet", ms: wf.deltanet_ms || 0 },
        { cls: "wf-seg-other", label: "Sync", ms: wf.overhead_ms || 0 },
      ].filter((x) => x.ms > 0);
      const tot = Math.max(segs.reduce((acc, x) => acc + x.ms, 0), 0.001);
      const barSegs = segs
        .map((seg) => {
          const pct = Math.max(2, (seg.ms / tot) * 100);
          return `<div class="wf-seg ${seg.cls}" style="width:${pct.toFixed(2)}%" title="${esc(`${seg.label}: ${fmtMs(seg.ms)}`)}"></div>`;
        })
        .join("");
      const legHtml = segs
        .map((seg) => `<span class="wf-leg-item"><span class="wf-swatch ${seg.cls}"></span>${esc(seg.label)} ${esc(fmtMs(seg.ms))}</span>`)
        .join("");
      bodyHtml = `
        <div class="wf-compare-lbl" style="margin-bottom:4px;">
          <span>Warm RAM→VRAM Link (${esc(active.io_mode)})</span>
          <span class="wf-compare-val wf-highlight">${esc(fmtMs(wf.compose_ms))} · ${esc(active.speedup_vs_prefill)}× vs ${esc(fmtMs(active.gold_prefix_ms))} prefill</span>
        </div>
        <div class="wf-bar-track">${barSegs}</div>
        <div class="wf-legend">${legHtml}</div>
        <div class="wf-meta-row">
          <span>Bytes: <strong>${esc(fmtBytesMiB(active.bytes_moved))}</strong> (${esc(active.kb_per_token)} KB/t)</span>
          <span>PCIe: <strong>${esc(fmtGbRate(active.upload_gb_per_s))}</strong></span>
          <span>Cold NVMe: <strong>${esc(fmtMs(wf.read_ms))}</strong> (${esc(fmtGbRate(active.nvme_read_gb_per_s))})</span>
          <span>Placed: <strong>${esc(fmtTokRate(active.context_placed_per_s))}</strong></span>
        </div>
      `;
    }

    baseHtml = `
      <div class="wf-block">
        <div class="wf-block-hdr">
          <span><strong>Bandwidth &amp; TTFT Waterfall</strong> · ${esc(active.subtitle)}</span>
          <span class="badge">[receipt baseline]</span>
        </div>
        <div class="wf-pill-row">${tabs}</div>
        ${bodyHtml}
        <div class="wf-receipt-row">
          <span class="muted-label">I/O: <code>${esc(active.io_mode || "—")}</code> · Format: <code>${esc(active.brick_format || "—")}</code></span>
          ${
            String(active.receipt_path || "").startsWith("ext://")
              ? `<span class="muted-label" title="Loaded from extra local receipts directory">📄 ${esc(active.receipt_path)}</span>`
              : `<button class="wf-receipt-link" data-open-receipt="${esc(active.receipt_path)}" title="Open committed JSON receipt in Studio Editor">📄 ${esc(active.receipt_path)}</button>`
          }
        </div>
      </div>
    `;
  }

  const ssdLabel = kvb3 ? (kvb3.ssd_spill_enabled ? "SSD Spill ON" : "SSD = OFF") : "";
  const kvb3Strip = kvb3
    ? `
      <div class="wf-contract-bar">
        <span class="badge ${kvb3.kvb3_live ? "badge-emerald" : ""}">${kvb3.kvb3_live ? "✓ KVB3 Active" : "⏳ KVB3 Phase 1 Schema Ready"}</span>
        <span class="badge">${esc(ssdLabel)} · TBW ${esc(kvb3.tbw_24h_gb ?? 0)}/${esc(kvb3.tbw_24h_cap_gb ?? 20)} GB</span>
        <span class="muted-label" style="font-size:10px;">Verify: CRC32C · model_arch_id · primer_hash · params_hash</span>
      </div>
    `
    : "";

  if (!liveHtml && !baseHtml && !kvb3Strip) return "";
  return `<div class="wf-panel">${liveHtml}${baseHtml}${kvb3Strip}</div>`;
}

function renderPerfPopover() {
  const pop = $("#perf-popover");
  if (!pop) return;
  if (!perfPopoverOpen) {
    pop.classList.add("hidden");
    return;
  }
  pop.classList.remove("hidden");

  const snap = perfSnapshot || { summary: perfSummary || {}, series: { kvlink: [], indexing: [], decode: [], dma: [] }, recent: [] };
  const s = snap.summary || perfSummary || {};
  const series = snap.series || { kvlink: [], indexing: [], decode: [], dma: [] };

  // Filter out cache hits from Indexing chart series
  const kvItems = series.kvlink || [];
  const idxItems = (series.indexing || []).filter((it) => !it.cached && it.tok_per_sec !== null && it.tok_per_sec !== undefined);
  const decItems = series.decode || [];
  const dmaItems = series.dma || [];

  const activeItems =
    perfActiveTab === "kvlink"
      ? kvItems
      : perfActiveTab === "indexing"
        ? idxItems
        : perfActiveTab === "decode"
          ? decItems
          : dmaItems;

  const recentSlice = activeItems.slice(-24);
  const defaultHover = recentSlice.length ? recentSlice[recentSlice.length - 1] : null;

  // 4 KPI Card values
  const lk = s.last_kvlink;
  const li = s.last_indexing;
  const isLive = Boolean(s.aggregate_live);
  const decAvg = s.decode_avg_individual_tps;
  const decAgg = s.decode_aggregate_tps;
  const infStudio = Number(s.inflight_studio || 0);
  const infEngine = s.inflight_engine;
  const freeSlots = s.free_request_slots;
  const totalActive = Math.max(infStudio, Number(infEngine || 0));

  const isKvScatter = perfActiveTab === "kvlink" && perfKvChartMode === "scatter";
  const scatterRes = isKvScatter
    ? renderPerfScatterPanel({
        items: kvItems,
        summary: s,
        scalingBaseline: snap.scaling_baseline || null,
        xAxisMode: perfScatterXAxis,
      })
    : null;

  const kvChartModeBar =
    perfActiveTab === "kvlink"
      ? `
        <div class="perf-chart-mode-bar">
          <span class="perf-chart-mode-title">${isKvScatter ? "Off-the-Curve Scaling &amp; Regression" : "Link Throughput &amp; Latency"}</span>
          <div id="perf-mode-toggle" class="perf-seg-toggle" role="group" aria-label="Link chart view mode">
            <button class="perf-seg-btn ${perfKvChartMode === "bars" ? "active" : ""}" type="button" data-perf-chart-mode="bars">Bars</button>
            <button class="perf-seg-btn ${perfKvChartMode === "scatter" ? "active" : ""}" type="button" data-perf-chart-mode="scatter">Scatter</button>
          </div>
        </div>
      `
      : "";

  const chartReadoutHtml = isKvScatter
    ? scatterRes.defaultHoverHtml
    : formatPerfHoverHtml(perfActiveTab, defaultHover);
  const chartBodyHtml = isKvScatter
    ? scatterRes.html
    : buildPerfChartSvg(perfActiveTab, activeItems, s);

  pop.innerHTML = `
    <div class="perf-pop-hdr">
      <div class="perf-pop-title">
        <span>⚡ Live Performance Telemetry</span>
        ${perfLoading ? `<span class="badge">syncing…</span>` : `<span class="badge">[measured]</span>`}
      </div>
      <div class="perf-pop-actions">
        <button id="perf-btn-refresh" class="btn btn-xs" title="Refresh telemetry &amp; Helios /metrics">↻ Refresh</button>
        <button id="perf-btn-clear" class="btn btn-xs btn-danger" title="Clear recorded history">Clear</button>
        <button id="perf-btn-close" class="btn btn-xs" title="Close (Esc)">✕</button>
      </div>
    </div>

    <div class="perf-kpi-grid">
      <div class="perf-kpi-card">
        <div class="perf-kpi-label"><span>Context Placed</span><span>⚡</span></div>
        <div class="perf-kpi-val kv">${esc(fmtTokRate(lk?.link_tok_per_sec))}</div>
        <div class="perf-kpi-sub" title="${esc(lk ? `${fmtMs(lk.compose_ms)} · ${lk.total_tokens} tok · ${lk.n_bricks} bricks${lk.effective_gb_per_s ? ` · ${fmtGbRate(lk.effective_gb_per_s)}` : ""}${lk.io_mode ? ` · ${lk.io_mode}` : ""}` : "No bus mount yet")}">
          ${lk ? `${esc(fmtMs(lk.compose_ms))}${lk.effective_gb_per_s ? ` · ${esc(fmtGbRate(lk.effective_gb_per_s))}` : ` · ${esc(fmtTokens(lk.total_tokens))} tok`}${lk.io_mode ? ` · ${esc(lk.io_mode)}` : ""}` : "No bus mount yet"}
        </div>
      </div>

      <div class="perf-kpi-card">
        <div class="perf-kpi-label"><span>Indexing (Prefill)</span><span>🧱</span></div>
        <div class="perf-kpi-val idx">${esc(fmtTokRate(li?.tok_per_sec))}</div>
        <div class="perf-kpi-sub" title="${esc(li ? `${li.label} · ${fmtMs(li.elapsed_ms)}` : "No cold extract yet")}">
          ${li ? `${esc(li.label)} · ${esc(fmtMs(li.elapsed_ms))}` : "No prefill yet"}
        </div>
      </div>

      <div class="perf-kpi-card">
        <div class="perf-kpi-label">
          <span>Decode (Avg / Agg)</span>
          ${isLive ? `<span class="perf-live-badge">LIVE</span>` : `<span>💬</span>`}
        </div>
        <div class="perf-kpi-val dec">${esc(decAvg ? `${fmtTokRate(decAvg)} avg` : fmtTokRate(decAgg))}</div>
        <div class="perf-kpi-sub" title="${s.decode_peak_aggregate_tps ? `Peak agg: ${fmtTokRate(s.decode_peak_aggregate_tps)}` : ""}">
          ${decAgg ? `agg ${esc(fmtTokRate(decAgg))}${s.decode_peak_aggregate_tps ? ` · pk ${esc(Math.round(s.decode_peak_aggregate_tps))}` : ""}` : "No turns yet"}
        </div>
      </div>

      <div class="perf-kpi-card">
        <div class="perf-kpi-label"><span>In-Flight</span><span>●</span></div>
        <div class="perf-kpi-val inf ${totalActive >= 1 ? "active" : ""}">${esc(totalActive)} active</div>
        <div class="perf-kpi-sub">
          studio ${esc(infStudio)} · eng ${infEngine !== null && infEngine !== undefined ? esc(infEngine) : "—"} · ${freeSlots !== null && freeSlots !== undefined ? `${esc(freeSlots)} free` : "slots —"}
        </div>
      </div>
    </div>

    <div class="perf-tabs" role="tablist">
      <button class="perf-tab ${perfActiveTab === "kvlink" ? "active" : ""}" data-perf-tab="kvlink">⚡ Link &amp; Waterfall <span class="perf-tab-count">${kvItems.length}</span></button>
      <button class="perf-tab ${perfActiveTab === "indexing" ? "active" : ""}" data-perf-tab="indexing">🧱 Indexing / Prefill (t/s) <span class="perf-tab-count">${idxItems.length}</span></button>
      <button class="perf-tab ${perfActiveTab === "decode" ? "active" : ""}" data-perf-tab="decode">💬 Decode &amp; TTFT (t/s) <span class="perf-tab-count">${decItems.length}</span></button>
      <button class="perf-tab ${perfActiveTab === "dma" ? "active" : ""}" data-perf-tab="dma">⇄ DMA Offload (MB/s) <span class="perf-tab-count">${dmaItems.length}</span></button>
    </div>

    ${perfActiveTab === "kvlink" ? renderPerfWaterfallPanel(snap) : ""}

    <div class="perf-chart-card">
      ${kvChartModeBar}
      <div id="perf-hover-readout" class="perf-hover-card">${chartReadoutHtml}</div>
      ${chartBodyHtml}
    </div>

    <div class="perf-history-wrap">
      <div class="section-hdr" style="margin-bottom:0;">
        <span>Recent Task History (Last 15)</span>
        <span class="muted-label">${(snap.recent || []).length} recorded</span>
      </div>
      <div class="perf-history-scroll">
        ${renderPerfRecentRows(snap.recent)}
      </div>
    </div>
  `;

  pop.querySelector("#perf-btn-close")?.addEventListener("click", () => {
    perfPopoverOpen = false;
    renderPerfPill();
    renderPerfPopover();
  });

  pop.querySelector("#perf-btn-refresh")?.addEventListener("click", () => {
    loadPerfSnapshot();
  });

  pop.querySelector("#perf-btn-clear")?.addEventListener("click", async () => {
    try {
      await sdk.perf.clear();
      await loadPerfSnapshot();
    } catch (err) {
      showBreadcrumb(`Clear telemetry failed: ${err.message}`);
    }
  });

  pop.querySelectorAll("[data-perf-tab]").forEach((tabBtn) => {
    tabBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      perfActiveTab = tabBtn.dataset.perfTab;
      renderPerfPopover();
    });
  });

  pop.querySelectorAll("[data-wf-baseline]").forEach((bBtn) => {
    bBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      perfActiveBaselineId = bBtn.dataset.wfBaseline;
      renderPerfPopover();
    });
  });

  pop.querySelectorAll("[data-open-receipt]").forEach((rBtn) => {
    rBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const rp = rBtn.dataset.openReceipt;
      if (!rp) return;
      perfPopoverOpen = false;
      renderPerfPill();
      renderPerfPopover();
      activeFilePath = rp;
      expandAncestors(rp);
      renderFilesList();
      sdk.ui.emitLocal("open_file", { path: rp });
    });
  });

  pop.querySelectorAll("[data-perf-chart-mode]").forEach((mBtn) => {
    mBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const nextMode = mBtn.dataset.perfChartMode === "scatter" ? "scatter" : "bars";
      if (perfKvChartMode !== nextMode) {
        perfKvChartMode = nextMode;
        renderPerfPopover();
      }
    });
  });

  pop.querySelectorAll("[data-scatter-xaxis]").forEach((xBtn) => {
    xBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const nextAxis = xBtn.dataset.scatterXaxis === "context_size" ? "context_size" : "edit_pos";
      if (perfScatterXAxis !== nextAxis) {
        perfScatterXAxis = nextAxis;
        renderPerfPopover();
      }
    });
  });

  const readoutEl = pop.querySelector("#perf-hover-readout");
  pop.querySelectorAll("[data-perf-idx]").forEach((gEl) => {
    const idx = Number(gEl.dataset.perfIdx);
    const item = recentSlice[idx];
    gEl.addEventListener("mouseenter", () => {
      pop.querySelectorAll(".perf-bar-hit.hovered").forEach((h) => h.classList.remove("hovered"));
      gEl.classList.add("hovered");
      if (readoutEl) readoutEl.innerHTML = formatPerfHoverHtml(perfActiveTab, item);
    });
  });

  if (isKvScatter && scatterRes) {
    pop.querySelectorAll("[data-scatter-idx]").forEach((gEl) => {
      const idx = Number(gEl.dataset.scatterIdx);
      const pt = scatterRes.points[idx];
      if (!pt) return;
      gEl.addEventListener("mouseenter", () => {
        pop.querySelectorAll(".ps-point-hit.hovered").forEach((h) => h.classList.remove("hovered"));
        gEl.classList.add("hovered");
        if (readoutEl) {
          readoutEl.innerHTML = formatScatterHoverHtml(pt.item, {
            regression: pt.regression,
            expectedStdMs: pt.expectedStdMs,
          });
        }
      });
    });
  }
}

async function loadPerfSnapshot() {
  perfLoading = true;
  if (perfPopoverOpen) renderPerfPopover();
  try {
    perfSnapshot = await sdk.perf.get();
    if (perfSnapshot?.summary) {
      perfSummary = perfSnapshot.summary;
    }
  } catch (err) {
    console.error("[KVDeck Studio] perf fetch error:", err);
  } finally {
    perfLoading = false;
    renderPerfPill();
    if (perfPopoverOpen) renderPerfPopover();
  }
}

function handlePerfSampleEvent(d) {
  if (!d) return;
  if (d.summary) {
    perfSummary = d.summary;
    renderPerfPill(perfSummary);
  }
  if (d.cleared) {
    perfSnapshot = {
      summary: d.summary || perfSummary || {},
      series: { kvlink: [], indexing: [], decode: [], dma: [] },
      recent: [],
      baselines: perfSnapshot?.baselines || [],
      kvb3_contract: perfSnapshot?.kvb3_contract || null,
      scaling_baseline: d.summary
        ? {
            prefill_tok_per_sec: d.summary.prefill_tok_per_sec,
            standard_prefill_slope_ms_per_tok: d.summary.standard_prefill_slope_ms_per_tok,
            baseline_source: d.summary.baseline_source,
          }
        : null,
    };
    if (perfPopoverOpen) renderPerfPopover();
    return;
  }
  if (perfSnapshot) {
    if (d.summary) {
      perfSnapshot.summary = d.summary;
      if (d.summary.standard_prefill_slope_ms_per_tok !== undefined) {
        perfSnapshot.scaling_baseline = {
          ...(perfSnapshot.scaling_baseline || {}),
          prefill_tok_per_sec: d.summary.prefill_tok_per_sec,
          standard_prefill_slope_ms_per_tok: d.summary.standard_prefill_slope_ms_per_tok,
          baseline_source: d.summary.baseline_source,
        };
      }
    }
    if (d.sample && d.category && perfSnapshot.series?.[d.category]) {
      const arr = perfSnapshot.series[d.category];
      arr.push(d.sample);
      if (arr.length > 120) arr.splice(0, arr.length - 120);
      perfSnapshot.recent = [...(perfSnapshot.recent || []), d.sample].slice(-30);
    }
    if (perfPopoverOpen) renderPerfPopover();
  }
}

function updateLoopPill(loop) {
  if (!loop) return;
  if (oscilloscopeCtrl) {
    oscilloscopeCtrl.pushLiveSample(loop);
    return;
  }
  const lp = $("#loop-pill");
  if (!lp) return;
  if (loop.p_loop === undefined && loop.p_loop === null && !loop.triggered) {
    return;
  }
  lp.classList.remove("hidden");
  const pVal = loop.p_loop !== null && loop.p_loop !== undefined ? Number(loop.p_loop).toFixed(2) : "—";
  const triggered = Boolean(loop.triggered || loop.nudge_close_think);
  const profTag = loop.profile ? ` · ${loop.profile}` : "";
  lp.textContent = triggered ? `⚠ p_loop ${pVal}${profTag} · nudge_close_think` : `p_loop ${pVal}${profTag}`;
  lp.className = `pill loop-pill-btn ${triggered ? "pill-loop-alert" : "pill-loop-ok"}`;
}

function showBreadcrumb(text, undoEventId = null) {
  const bar = $("#breadcrumb-bar");
  bar.classList.remove("hidden");
  bar.innerHTML = `
    <span>${esc(text)}</span>
    <span style="display:flex;gap:6px;align-items:center;">
      ${undoEventId ? `<button class="btn btn-xs" id="bc-undo-btn">↶ Undo</button>` : ""}
      <button class="btn btn-xs" id="bc-close-btn">✕</button>
    </span>
  `;
  bar.querySelector("#bc-close-btn")?.addEventListener("click", () => bar.classList.add("hidden"));
  bar.querySelector("#bc-undo-btn")?.addEventListener("click", async () => {
    await sdk.events.undo(undoEventId);
    bar.classList.add("hidden");
  });
}

const notFound = (res, kept) => (res.missing?.length ? ` · Not found: ${res.missing.join(", ")}. Kept in ${kept}.` : "") + (res.forgotten_line ? ` · ${res.forgotten_line}` : "");

// ---------------------------------------------------------------------------
// Left Rail Renderers
// ---------------------------------------------------------------------------

async function loadFilesList() {
  try {
    const q = ($("#file-filter")?.value || "").trim();
    const res = await sdk.files.list(q);
    cachedFiles = res.files || [];
    filesLoadedOnce = true;
    renderFilesList();
  } catch (err) {
    filesLoadedOnce = true;
    $("#file-tree").innerHTML = `<div class="muted-label">Failed to load files: ${esc(err.message)}</div>`;
  }
}

function expandAncestors(filePath) {
  if (!filePath || !filePath.includes("/")) return;
  const parts = filePath.split("/");
  let acc = "";
  for (let i = 0; i < parts.length - 1; i++) {
    acc = acc ? `${acc}/${parts[i]}` : parts[i];
    expandedDirs.add(acc);
  }
}

function buildFileTree(files, mountedByPath) {
  const root = {
    name: "",
    path: "",
    kind: "dir",
    dirs: new Map(),
    files: [],
    totalFiles: 0,
    mountedCount: 0,
    hasHot: false,
  };

  for (const f of files) {
    const parts = String(f.path || "").split("/").filter(Boolean);
    if (!parts.length) continue;
    const brick = mountedByPath.get(f.path);
    const isMounted = Boolean(brick);
    const isHot = brick?.tier === "T2";

    let cur = root;
    cur.totalFiles += 1;
    if (isMounted) cur.mountedCount += 1;
    if (isHot) cur.hasHot = true;

    for (let i = 0; i < parts.length - 1; i++) {
      const seg = parts[i];
      const dirPath = cur.path ? `${cur.path}/${seg}` : seg;
      let child = cur.dirs.get(seg);
      if (!child) {
        child = {
          name: seg,
          path: dirPath,
          kind: "dir",
          dirs: new Map(),
          files: [],
          totalFiles: 0,
          mountedCount: 0,
          hasHot: false,
        };
        cur.dirs.set(seg, child);
      }
      child.totalFiles += 1;
      if (isMounted) child.mountedCount += 1;
      if (isHot) child.hasHot = true;
      cur = child;
    }

    cur.files.push({
      name: parts[parts.length - 1],
      path: f.path,
      kind: "file",
      file: f,
      brick,
    });
  }
  return root;
}

function collectAllDirPaths(node, out = []) {
  for (const dir of node.dirs.values()) {
    out.push(dir.path);
    collectAllDirPaths(dir, out);
  }
  return out;
}

function renderIndentGuides(depth) {
  if (depth <= 0) return "";
  let html = `<span class="tree-guides">`;
  for (let d = 0; d < depth; d++) {
    html += `<span class="tree-guide" style="left:${13 + d * 14}px;"></span>`;
  }
  html += `</span>`;
  return html;
}

function renderFilesList() {
  const host = $("#file-tree");
  const st = sdk.getState();
  const mountedByPath = new Map((st?.activeBricks || []).filter((b) => b.file).map((b) => [b.file, b]));
  const filterQuery = ($("#file-filter")?.value || "").trim();

  const there = new Set(cachedFiles.map((f) => f.path));
  const gone = unsavedFiles.filter((p) => !there.has(p) && p.toLowerCase().includes(filterQuery.toLowerCase()));
  const files = [...cachedFiles, ...gone.map((path) => ({ path }))];

  if (!files.length) {
    host.innerHTML = `<div class="muted-label" style="padding:8px;">${filesLoadedOnce ? "No matching files" : "Loading workspace…"}</div>`;
    return;
  }

  const tree = buildFileTree(files, mountedByPath);
  const rows = [];

  const renderNode = (dirNode, depth) => {
    const sortedDirs = Array.from(dirNode.dirs.values()).sort((a, b) => a.name.localeCompare(b.name));
    const sortedFiles = [...dirNode.files].sort((a, b) => a.name.localeCompare(b.name));

    for (const d of sortedDirs) {
      const isOpen = Boolean(filterQuery) || expandedDirs.has(d.path);
      const padLeft = 6 + depth * 14;
      const mountedBadge = d.mountedCount
        ? `<span class="badge ${d.hasHot ? "badge-T2" : "badge-T1"}" title="${d.mountedCount} mounted KV brick(s)">${d.mountedCount} KV</span>`
        : "";
      rows.push(`
        <div class="tree-folder-row" role="treeitem" tabindex="0" aria-expanded="${isOpen ? "true" : "false"}" data-dir="${esc(d.path)}" style="padding-left:${padLeft}px;">
          ${renderIndentGuides(depth)}
          <div class="file-row-main">
            <span class="tree-chevron" aria-hidden="true">${isOpen ? "▾" : "▸"}</span>
            <span class="tree-folder-icon" aria-hidden="true">${isOpen ? "📂" : "📁"}</span>
            <span class="tree-folder-name" title="${esc(d.path)}">${esc(d.name)}</span>
          </div>
          <span class="tree-folder-meta">
            ${mountedBadge}
            <span class="tree-count">${d.totalFiles}</span>
          </span>
        </div>
      `);
      if (isOpen) {
        renderNode(d, depth + 1);
      }
    }

    for (const entry of sortedFiles) {
      const f = entry.file;
      const b = entry.brick;
      const tier = b ? b.tier : "";
      const modeIcon = f.mode === "ro" ? "🔒" : f.mode === "confirm_write" ? "🛡️" : "";
      const padLeft = 18 + depth * 14;
      const isActive = activeFilePath === f.path;
      rows.push(`
        <div class="file-row ${isActive ? "active" : ""}" role="treeitem" tabindex="0" aria-selected="${isActive ? "true" : "false"}" data-path="${esc(f.path)}" style="padding-left:${padLeft}px;">
          ${renderIndentGuides(depth)}
          <div class="file-row-main">
            <span class="tier-dot ${esc(tier)}" aria-hidden="true" title="${tier ? `Mounted ${tier}` : "Not mounted"}"></span>
            <span class="file-path" title="${esc(f.path)}">${esc(entry.name)}</span>
          </div>
          <span style="display:flex;align-items:center;gap:4px;flex-shrink:0;">
            ${unsavedFiles.includes(f.path) ? `<span class="unsaved-dot" role="img" aria-label="Not saved yet" title="Not saved yet"></span>` : ""}
            ${modeIcon ? `<span title="Guardrail mode: ${esc(f.mode)}">${modeIcon}</span>` : ""}
            ${
              b
                ? `<span class="badge badge-${esc(tier)}">${esc(tier)}</span>`
                : `<button type="button" class="btn btn-xs file-mount-btn" data-mount="${esc(f.path)}" aria-label="Mount ${esc(f.path)} to GPU KV" title="Mount to GPU KV">+</button>`
            }
          </span>
        </div>
      `);
    }
  };

  renderNode(tree, 0);
  host.innerHTML = rows.join("");

  const toggleDir = (dir) => {
    if (expandedDirs.has(dir)) expandedDirs.delete(dir);
    else expandedDirs.add(dir);
    renderFilesList();
    const refocus = host.querySelector(`.tree-folder-row[data-dir="${CSS.escape(dir)}"]`);
    if (refocus) refocus.focus();
  };

  host.querySelectorAll(".tree-folder-row").forEach((row) => {
    row.addEventListener("click", () => toggleDir(row.dataset.dir));
    row.addEventListener("keydown", (ev) => {
      const items = Array.from(host.querySelectorAll('[role="treeitem"]'));
      const idx = items.indexOf(row);
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        toggleDir(row.dataset.dir);
      } else if (ev.key === "ArrowRight" && !expandedDirs.has(row.dataset.dir)) {
        ev.preventDefault();
        toggleDir(row.dataset.dir);
      } else if (ev.key === "ArrowLeft" && expandedDirs.has(row.dataset.dir)) {
        ev.preventDefault();
        toggleDir(row.dataset.dir);
      } else if (ev.key === "ArrowDown" && idx >= 0 && idx + 1 < items.length) {
        ev.preventDefault();
        items[idx + 1].focus();
      } else if (ev.key === "ArrowUp" && idx > 0) {
        ev.preventDefault();
        items[idx - 1].focus();
      }
    });
  });

  host.querySelectorAll(".file-row").forEach((row) => {
    row.addEventListener("keydown", (ev) => {
      if (ev.target.closest(".file-mount-btn")) return;
      const items = Array.from(host.querySelectorAll('[role="treeitem"]'));
      const idx = items.indexOf(row);
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        row.click();
      } else if (ev.key === "ArrowDown" && idx >= 0 && idx + 1 < items.length) {
        ev.preventDefault();
        items[idx + 1].focus();
      } else if (ev.key === "ArrowUp" && idx > 0) {
        ev.preventDefault();
        items[idx - 1].focus();
      }
    });
    row.addEventListener("click", (ev) => {
      if (ev.target.closest(".file-mount-btn")) return;
      const p = row.dataset.path;
      activeFilePath = p;
      expandAncestors(p);
      renderFilesList();
      sdk.ui.emitLocal("open_file", { path: p });
    });
  });

  host.querySelectorAll(".file-mount-btn").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const p = btn.dataset.mount;
      try {
        await sdk.kv.mountFile(p, "T1");
        showBreadcrumb(`Mounted ${p} onto GPU KV bus`);
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`Mount failed: ${err.message}`);
      }
    });
  });
}

let dismissedBusMutationRev = null;

function renderLensesAndBricks(st) {
  $("#bus-rev-badge").textContent = `rev ${st.busRevision || 1}`;
  const activeHost = $("#active-bricks-list");
  const bricks = st.activeBricks || [];
  const mut = st.lastBusMutation && st.lastBusMutation.bus_revision !== dismissedBusMutationRev ? st.lastBusMutation : null;
  const frontSet = new Set(mut?.front_ids || []);
  const backSet = new Set(mut?.back_ids || []);

  let mutBannerHtml = "";
  if (mut) {
    const isEvict = String(mut.action || "").includes("evict");
    const isMid = Boolean(mut.back_count > 0);
    const titleStr = isEvict
      ? isMid
        ? `✂ MID-BUS EVICT · Slot #${mut.slot_num}/${mut.total_bricks} GONE`
        : `✂ EVICTED · ${mut.title}`
      : isMid
        ? `⚡ MID-BUS PATCH · Slot #${mut.slot_num}/${mut.total_bricks} IN PLACE`
        : `⚡ HOT-PATCHED · ${mut.title}`;
    const detailStr = isEvict
      ? `${esc(mut.title)} removed (0 ghosts) · ${mut.front_count} FRONT (${fmtTokens(mut.front_tokens)}t) + ${mut.back_count} BACK (${fmtTokens(mut.back_tokens)}t) UNTOUCHED · RoPE link ${Number(mut.compose_ms || 0).toFixed(1)}ms`
      : `${esc(mut.title)} rev v${mut.rev || 2} (${Number(mut.patch_extract_ms || 0).toFixed(1)}ms) · ${mut.front_count} FRONT (${fmtTokens(mut.front_tokens)}t) + ${mut.back_count} BACK (${fmtTokens(mut.back_tokens)}t) UNTOUCHED (0ms · RoPE ${Number(mut.compose_ms || 0).toFixed(1)}ms)`;
    mutBannerHtml = `
      <div class="bus-mutation-banner ${isEvict ? "is-evict" : "is-patch"}" data-director="mid-bus-banner">
        <div class="bus-mutation-hdr">
          <span>${esc(titleStr)}</span>
          <button class="btn btn-xs" id="bus-mut-dismiss" title="Dismiss banner">✕</button>
        </div>
        <div class="bus-mutation-detail">${detailStr}</div>
      </div>
    `;
  }

  if (!bricks.length) {
    activeHost.innerHTML = `${mutBannerHtml}<div class="muted-label">No active bricks mounted.</div>`;
  } else {
    let tokCursor = 0;
    activeHost.innerHTML =
      mutBannerHtml +
      bricks
        .map((b, idx) => {
          const toks = Number(b.tokens || 0);
          const spanStart = tokCursor;
          const spanEnd = tokCursor + toks;
          tokCursor = spanEnd;
          const ttlBadge =
            b.tier === "T3" && b.ttl_turns
              ? `<span class="badge badge-warn">TTL ${Math.max(0, b.ttl_turns - (b.age_turns || 0))}t</span>`
              : "";
          const isPatched = mut && !String(mut.action || "").includes("evict") && mut.brick_id === b.id;
          const isFront = mut && frontSet.has(b.id);
          const isBack = mut && backSet.has(b.id);
          const cardCls = isPatched ? "is-patched" : isFront ? "is-front" : isBack ? "is-back" : "";
          const mutBadge = isPatched
            ? `<span class="badge badge-warn" title="Recompiled only this brick (${Number(mut.patch_extract_ms || 0).toFixed(1)}ms)">⚡ PATCHED ${Number(mut.patch_extract_ms || 0).toFixed(0)}ms</span>`
            : isFront
              ? `<span class="badge badge-emerald" title="Untouched leading brick (0ms re-prefill)">FRONT · 0ms</span>`
              : isBack
                ? `<span class="badge badge-T1" title="Untouched trailing brick (0ms re-prefill, <1ms RoPE shift)">BACK · 0ms</span>`
                : "";
          const openAttr = b.file ? `data-open-brick-file="${esc(b.file)}"` : "";
          return `
            <div class="brick-card ${cardCls}" data-brick-id="${esc(b.id)}" data-bus-slot="${idx + 1}" ${openAttr}>
              <div class="brick-card-top">
                <span class="brick-title" title="${esc(b.kind === "subdoc" && b.file ? `${b.file}: ${b.title}` : b.file || b.title)}"><span class="bus-slot-tag">#${idx + 1}</span> ${esc(b.title)}</span>
                <span style="display:flex;gap:3px;align-items:center;">${mutBadge}<span class="badge badge-${esc(b.tier)}">${esc(b.tier)}</span></span>
              </div>
              <div class="brick-card-meta">
                <span>${fmtTokens(spanStart)}–${fmtTokens(spanEnd)}t (${fmtTokens(toks)}t) · v${b.rev || 1} · <span class="badge badge-res">${esc(b.residency || "VRAM_ACTIVE")}</span> ${ttlBadge}</span>
                <span style="display:flex;gap:3px;">
                  ${b.tier === "T3" ? `<button class="btn btn-xs" data-pin="${esc(b.id)}">📌</button>` : ""}
                  ${b.tier !== "T0" ? `<button class="btn btn-xs" data-evict="${esc(b.id)}" title="Evict to T4 Vault">✕</button>
                  <button class="btn btn-xs" data-more="${esc(b.id)}" aria-haspopup="dialog" aria-label="Take out or forget ${esc(b.title)}" title="Take it out, or forget it for good">⋯</button>` : ""}
                </span>
              </div>
            </div>
          `;
        })
        .join("");
  }

  activeHost.querySelector("#bus-mut-dismiss")?.addEventListener("click", () => {
    dismissedBusMutationRev = mut?.bus_revision ?? null;
    renderLensesAndBricks(sdk.getState());
  });
  activeHost.querySelectorAll("[data-open-brick-file]").forEach((card) => {
    card.addEventListener("click", (ev) => {
      if (ev.target.closest("button")) return;
      const fp = card.dataset.openBrickFile;
      if (fp) {
        activeFilePath = fp;
        sdk.ui.emitLocal("open_file", { path: fp });
      }
    });
  });
  activeHost.querySelectorAll("[data-evict]").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const evictedId = btn.dataset.evict;
      await sdk.kv.evict(evictedId);
      await sdk.refreshState();
      window.dispatchEvent(new CustomEvent("kvlink:brick-evicted", { detail: { brickId: evictedId } }));
    });
  });
  activeHost.querySelectorAll("[data-pin]").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      await sdk.kv.pin(btn.dataset.pin, true);
      await sdk.refreshState();
    });
  });

  if (w0RailCtrl) {
    w0RailCtrl.render(st.workingMemory);
  }

  // T4 Vault
  const vault = st.vaultBricks || [];
  $("#vault-count").textContent = String(vault.length);
  const vaultHost = $("#vault-bricks-list");
  vaultHost.innerHTML = vault.length
    ? vault
        .map(
          (v) => `
      <div class="brick-card">
        <div class="brick-card-top">
          <span class="brick-title" title="${esc(v.title)}">${esc(v.title)}</span>
          <span style="display:flex;gap:3px;">
            <button class="btn btn-xs btn-accent" data-recall="${esc(v.id)}">Recall</button>
            <button class="btn btn-xs" data-more="${esc(v.id)}" aria-haspopup="dialog" aria-label="Forget ${esc(v.title)}" title="Forget it for good">⋯</button>
          </span>
        </div>
        <div class="brick-card-meta"><span>${fmtTokens(v.tokens)} tok · ${esc(v.residency || "TEXT_ONLY")}</span></div>
      </div>
    `
        )
        .join("")
    : `<div class="muted-label">Vault empty.</div>`;

  vaultHost.querySelectorAll("[data-recall]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const recalledId = btn.dataset.recall;
      await sdk.kv.mountEntity(recalledId, "T1");
      await sdk.refreshState();
      window.dispatchEvent(new CustomEvent("kvlink:brick-recalled", { detail: { brickId: recalledId } }));
    });
  });

  document.querySelectorAll("#active-bricks-list [data-more], #vault-bricks-list [data-more]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const id = btn.dataset.more;
      const loaded = bricks.find((b) => b.id === id);
      const name = (loaded || vault.find((v) => v.id === id))?.title || id;
      openFileActions({ ...keptWith, id, name, takeOut: loaded && ((i) => sdk.kv.evict(i)) });
    });
  });

  // Lenses list & selector
  const lenses = st.lenses || [];
  const activeLensId = st.activeLens?.id || "code_default";
  const lensSelect = $("#lens-select");
  lensSelect.innerHTML = lenses
    .map((l) => `<option value="${esc(l.id)}" ${l.id === activeLensId ? "selected" : ""}>${esc(l.name)}</option>`)
    .join("");

  const lensesHost = $("#lenses-list");
  lensesHost.innerHTML = lenses
    .map(
      (l) => `
    <div class="brick-card">
      <div class="brick-card-top">
        <span class="brick-title">${esc(l.name)}</span>
        ${
          l.id === activeLensId
            ? `<span class="badge badge-emerald">Active</span>`
            : `<button class="btn btn-xs" data-lens="${esc(l.id)}">Activate</button>`
        }
      </div>
      <div class="brick-card-meta">
        <span>${(l.mounted_ids || []).length} T1 · ${l.hot_id ? "1 Hot T2" : "0 Hot"}</span>
      </div>
    </div>
  `
    )
    .join("");

  lensesHost.querySelectorAll("[data-lens]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.lenses.activate(btn.dataset.lens);
      await sdk.refreshState();
    });
  });

  renderSnapshots(st);
  window.dispatchEvent(new CustomEvent("kvlink:bus-rendered", { detail: { bricks: bricks.length } }));
}

function fmtSignedTokens(delta) {
  const n = Number(delta || 0);
  if (n === 0) return "±0 tok";
  const sign = n > 0 ? "+" : "-";
  const abs = Math.abs(n);
  return `${sign}${fmtTokens(abs)} tok`;
}

function renderSnapshotDiffHtml(diff) {
  if (!diff) return "";
  const delta = Number(diff.token_delta || 0);
  const deltaCls = delta > 0 ? "diff-delta-pos" : delta < 0 ? "diff-delta-neg" : "diff-delta-zero";
  const added = diff.added || [];
  const removed = diff.removed || [];
  const reordered = diff.reordered || [];
  const unchanged = diff.unchanged || [];
  const hasChanges = added.length > 0 || removed.length > 0 || reordered.length > 0;

  const lines = [];
  for (const it of added) {
    lines.push(`
      <div class="diff-line diff-line-add" title="Added in current bus: ${esc(it.file || it.title)}">
        <span class="diff-line-name">+ ${esc(it.title)}</span>
        <span>+${fmtTokens(it.tokens)}</span>
      </div>
    `);
  }
  for (const it of removed) {
    lines.push(`
      <div class="diff-line diff-line-rem" title="Removed vs snapshot: ${esc(it.file || it.title)}">
        <span class="diff-line-name">− ${esc(it.title)}</span>
        <span>−${fmtTokens(it.tokens)}</span>
      </div>
    `);
  }
  for (const it of reordered) {
    lines.push(`
      <div class="diff-line diff-line-reord" title="Reordered #${it.from_index + 1} → #${it.to_index + 1}">
        <span class="diff-line-name">⇅ ${esc(it.title)}</span>
        <span>#${it.from_index + 1}→#${it.to_index + 1}</span>
      </div>
    `);
  }

  return `
    <div class="snap-diff-box">
      <div class="snap-diff-hdr">
        <span>vs Current Bus</span>
        <span class="badge ${deltaCls}">Δ ${esc(fmtSignedTokens(delta))}</span>
      </div>
      <div class="snap-diff-list">
        ${lines.join("")}
        <div class="diff-line-unchanged">
          ${hasChanges ? `✓ ${unchanged.length} unchanged brick${unchanged.length === 1 ? "" : "s"}` : `✓ Identical to current bus (${unchanged.length} brick${unchanged.length === 1 ? "" : "s"})`}
        </div>
      </div>
    </div>
  `;
}

function renderSnapshots(st) {
  const host = $("#snapshots-list");
  if (!host) return;
  const snaps = [...(st.snapshots || [])].reverse();
  const validIds = new Set(snaps.map((s) => s.id));
  for (const key of Array.from(openSnapshotDiffs.keys())) {
    if (!validIds.has(key)) openSnapshotDiffs.delete(key);
  }

  if (!snaps.length) {
    host.innerHTML = `<div class="muted-label">No snapshots saved yet. Capture the active KV bus with 📸 Snapshot.</div>`;
    return;
  }

  host.innerHTML = snaps
    .map((s) => {
      const count = (s.brick_ids || []).length;
      const diffOpen = openSnapshotDiffs.has(s.id);
      const diffData = openSnapshotDiffs.get(s.id);
      const titlesTip = (s.brick_titles || []).join(", ");
      return `
        <div class="snap-card" data-snap-id="${esc(s.id)}">
          <div class="brick-card-top">
            <span class="brick-title" title="${esc(s.note ? `${s.name} — ${s.note}` : titlesTip || s.name)}">📸 ${esc(s.name)}</span>
            <span class="badge">r${esc(s.bus_revision || 1)}</span>
          </div>
          <div class="brick-card-meta">
            <span title="${esc(titlesTip)}">${count} brick${count === 1 ? "" : "s"} · ${fmtTokens(s.total_tokens)} tok</span>
            <span class="snap-actions">
              <button class="btn btn-xs btn-accent" data-snap-restore="${esc(s.id)}" title="Restore this snapshot onto the GPU KV bus (undoable)">Restore</button>
              <button class="btn btn-xs ${diffOpen ? "btn-emerald" : ""}" data-snap-diff="${esc(s.id)}" title="Toggle structural diff vs current bus">Diff</button>
              <button class="btn btn-xs btn-danger" data-snap-delete="${esc(s.id)}" title="Delete snapshot">✕</button>
            </span>
          </div>
          ${diffOpen ? renderSnapshotDiffHtml(diffData) : ""}
        </div>
      `;
    })
    .join("");

  host.querySelectorAll("[data-snap-restore]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sid = btn.dataset.snapRestore;
      try {
        const res = await sdk.snapshots.restore(sid);
        const skipped = (res.skipped_denied || []).length;
        const suffix = skipped ? ` (${skipped} denied skipped)` : "";
        showBreadcrumb(`Restored snapshot "${res.snapshot?.name || sid}"${suffix}${notFound(res, "the set")}`, res.undo_event_id || null);
        openSnapshotDiffs.delete(sid);
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`Restore snapshot failed: ${err.message}`);
      }
    });
  });

  host.querySelectorAll("[data-snap-diff]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sid = btn.dataset.snapDiff;
      if (openSnapshotDiffs.has(sid)) {
        openSnapshotDiffs.delete(sid);
        renderSnapshots(sdk.getState() || st);
        return;
      }
      try {
        const diff = await sdk.snapshots.diff(sid, "current");
        openSnapshotDiffs.set(sid, diff);
        renderSnapshots(sdk.getState() || st);
      } catch (err) {
        showBreadcrumb(`Snapshot diff failed: ${err.message}`);
      }
    });
  });

  host.querySelectorAll("[data-snap-delete]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sid = btn.dataset.snapDelete;
      try {
        await sdk.snapshots.remove(sid);
        openSnapshotDiffs.delete(sid);
        showBreadcrumb("Deleted context snapshot");
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`Delete snapshot failed: ${err.message}`);
      }
    });
  });
}

async function saveNamedSnapshot() {
  const st = sdk.getState();
  const defaultName = `Snapshot #${(st?.snapshots?.length || 0) + 1}`;
  const rawName = await openPromptDialog({
    title: "Save Context Snapshot",
    label: "Snapshot name",
    defaultValue: defaultName,
    placeholder: defaultName,
    confirmLabel: "Save Snapshot",
  });
  if (rawName === null) return;
  const name = rawName.trim() || defaultName;
  try {
    const res = await sdk.snapshots.save(name);
    const snap = res.snapshot || {};
    showBreadcrumb(`Saved snapshot "${snap.name || name}" (${(snap.brick_ids || []).length} bricks · ${fmtTokens(snap.total_tokens)} tok)`);
    await sdk.refreshState();
  } catch (err) {
    showBreadcrumb(`Snapshot failed: ${err.message}`);
  }
}

function buildThreadTreeRows(threads) {
  const byId = new Map();
  for (const t of threads || []) byId.set(t.id, t);

  const childrenMap = new Map();
  const roots = [];
  for (const t of threads || []) {
    if (t.parent_id && byId.has(t.parent_id) && t.parent_id !== t.id) {
      if (!childrenMap.has(t.parent_id)) childrenMap.set(t.parent_id, []);
      childrenMap.get(t.parent_id).push(t);
    } else {
      roots.push(t);
    }
  }

  const byCreated = (a, b) => Number(a.created_at || 0) - Number(b.created_at || 0);
  roots.sort(byCreated);
  for (const list of childrenMap.values()) list.sort(byCreated);

  const flat = [];
  const walk = (node, depth, ancestorContinues, isLast) => {
    flat.push({ node, depth, ancestorContinues: [...ancestorContinues], isLast });
    const kids = childrenMap.get(node.id) || [];
    kids.forEach((child, idx) => {
      const childIsLast = idx === kids.length - 1;
      const nextAncestors = depth > 0 ? [...ancestorContinues, !isLast] : ancestorContinues;
      walk(child, depth + 1, nextAncestors, childIsLast);
    });
  };

  roots.forEach((r, idx) => walk(r, 0, [], idx === roots.length - 1));
  return flat;
}

function renderForkGuides(depth, ancestorContinues, isLast) {
  if (depth <= 0) return "";
  const step = 16;
  const width = depth * step;
  const parts = [];
  for (let d = 0; d < depth - 1; d++) {
    if (ancestorContinues[d]) {
      parts.push(`<span class="fork-guide-v" style="left:${d * step + 7}px;"></span>`);
    }
  }
  const elbowLeft = (depth - 1) * step + 7;
  parts.push(`<span class="fork-guide-elbow" style="left:${elbowLeft}px;"></span>`);
  if (!isLast) {
    parts.push(`<span class="fork-guide-stem" style="left:${elbowLeft}px;"></span>`);
  }
  return `<div class="fork-tree-guides" style="width:${width}px;">${parts.join("")}</div>`;
}

let chatSearchQuery = "";
const collapsedProjects = new Set();

function renderThreadRowHtml(row, st, lenses) {
  const { node: t, depth, ancestorContinues, isLast } = row;
  const isActive = t.id === st.activeThreadId;
  const isEditing = editingThreadId === t.id;
  const turnCount = (t.turns || []).length;
  const brickCount = (t.mounted_brick_ids || []).length;
  const projObj = lenses.find((l) => l.id === (t.project_id || t.lens_id));
  const forkBadge = t.parent_id
    ? `<span class="badge badge-fork" title="Forked at turn ${t.fork_turn_index ?? 0}">↳ @T${esc(t.fork_turn_index ?? 0)}</span>`
    : "";
  const ctxBadge = brickCount ? `<span class="badge" title="${brickCount} saved KV bricks">${brickCount}b</span>` : "";
  return `
    <div class="fork-tree-row">
      ${renderForkGuides(depth, ancestorContinues, isLast)}
      <div class="fork-card ${isActive ? "active" : ""} ${!t.parent_id ? "root" : ""}" data-tid="${esc(t.id)}">
        <div class="fork-card-top">
          <div class="fork-title-wrap">
            <span class="fork-node-icon" aria-hidden="true">${t.pinned ? "📌" : t.parent_id ? "⑂" : "💬"}</span>
            ${
              isEditing
                ? `<input class="fork-rename-input" data-rename-input="${esc(t.id)}" value="${esc(t.title)}" aria-label="Rename conversation" />`
                : `<span class="brick-title" title="${esc(t.title)}">${esc(t.title)}</span>`
            }
          </div>
          <span class="badge">${turnCount}t</span>
        </div>
        <div class="fork-card-meta">
          <div class="fork-card-badges">
            ${forkBadge}
            ${ctxBadge}
            ${t.pinned && projObj ? `<span class="badge">${esc(projObj.name)}</span>` : ""}
            ${isActive ? `<span class="badge badge-emerald">active</span>` : ""}
          </div>
          <div class="fork-card-actions">
            <button type="button" class="btn btn-xs" data-thread-pin="${esc(t.id)}" data-pinned="${t.pinned ? "1" : "0"}" aria-label="${t.pinned ? "Unpin conversation" : "Pin conversation"}" title="${t.pinned ? "Unpin" : "Pin to top"}">${t.pinned ? "★" : "☆"}</button>
            <button type="button" class="btn btn-xs" data-thread-rename="${esc(t.id)}" aria-label="Rename conversation" title="Rename conversation">✎</button>
            <button type="button" class="btn btn-xs btn-accent" data-thread-fork="${esc(t.id)}" aria-label="Fork conversation" title="Fork a shared-VRAM branch">⑂</button>
            <button type="button" class="btn btn-xs btn-danger" data-thread-delete="${esc(t.id)}" aria-label="Delete conversation" title="Delete conversation">✕</button>
          </div>
        </div>
      </div>
    </div>
  `;
}

function renderThreads(st) {
  const host = $("#threads-list");
  if (!host) return;
  const allThreads = st.threads || [];
  const lenses = st.lenses || [];
  const q = String(chatSearchQuery || "").trim().toLowerCase();
  const matchesQuery = (t) => {
    if (!q) return true;
    const hay = `${t.title || ""} ${(t.turns || []).map((x) => x.user || "").join(" ")}`.toLowerCase();
    return hay.includes(q);
  };
  const threads = allThreads.filter(matchesQuery);
  if (!allThreads.length) {
    host.innerHTML = `<div class="muted-label">No conversations yet. Click <strong>+ New Chat</strong> to begin.</div>`;
    return;
  }

  const pinned = threads.filter((t) => t.pinned);
  const parts = [];

  // 1. Pinned Conversations Section
  if (pinned.length) {
    const pinRows = buildThreadTreeRows(pinned);
    parts.push(`
      <div class="chat-group-sec">
        <div class="section-hdr"><span>📌 Pinned</span><span class="badge">${pinned.length}</span></div>
        <div class="fork-tree">${pinRows.map((r) => renderThreadRowHtml(r, st, lenses)).join("")}</div>
      </div>
    `);
  }

  // 2. Projects (Context Lenses + Conversations Inside Each Project — never duplicate Pinned chats)
  if (lenses.length) {
    parts.push(`<div class="section-hdr" style="margin-top:6px;"><span>📁 Projects (Context Lenses)</span><span class="badge">${lenses.length}</span></div>`);
    for (const proj of lenses) {
      const allProjThreads = threads.filter((t) => (t.project_id || t.lens_id) === proj.id);
      const projThreads = allProjThreads.filter((t) => !t.pinned);
      const pinnedInProj = allProjThreads.length - projThreads.length;
      if (q && !allProjThreads.length && !String(proj.name || "").toLowerCase().includes(q)) continue;
      const isCollapsed = collapsedProjects.has(proj.id);
      const isCurrentLens = st.activeLens?.id === proj.id;
      const nBricks = (proj.mounted_ids || []).length + (proj.hot_id ? 1 : 0);
      const projRows = buildThreadTreeRows(projThreads);
      const projBadgeTitle = pinnedInProj ? `${allProjThreads.length} chat(s) total (${pinnedInProj} pinned above)` : `${allProjThreads.length} chat(s)`;
      parts.push(`
        <div class="project-folder ${isCurrentLens ? "is-active-proj" : ""}" data-project-folder="${esc(proj.id)}">
          <div class="project-folder-hdr">
            <button type="button" class="project-toggle-btn" data-proj-toggle="${esc(proj.id)}" aria-expanded="${isCollapsed ? "false" : "true"}">
              <span aria-hidden="true">${isCollapsed ? "▸" : "▾"}</span>
              <span class="project-name">${esc(proj.name)}</span>
              <span class="badge" title="${esc(projBadgeTitle)}">${nBricks}b · ${allProjThreads.length}c</span>
            </button>
            <button type="button" class="btn btn-xs" data-proj-new-chat="${esc(proj.id)}" aria-label="New chat in ${esc(proj.name)}" title="New chat inside ${esc(proj.name)}">+</button>
          </div>
          ${
            isCollapsed
              ? ""
              : `<div class="project-folder-body fork-tree">${
                  projRows.length
                    ? projRows.map((r) => renderThreadRowHtml(r, st, lenses)).join("")
                    : pinnedInProj
                    ? `<div class="muted-label" style="padding:4px 6px;">${pinnedInProj} chat${pinnedInProj > 1 ? "s" : ""} pinned above</div>`
                    : `<div class="muted-label" style="padding:4px 6px;">No chats yet — click + above</div>`
                }</div>`
          }
        </div>
      `);
    }
  }

  // 3. Unassigned / Quick Chats (excluding Pinned chats already shown above)
  const lensIds = new Set(lenses.map((l) => l.id));
  const unassigned = threads.filter((t) => !t.pinned && (!t.project_id || !lensIds.has(t.project_id)));
  if (unassigned.length || !lenses.length) {
    const uRows = buildThreadTreeRows(unassigned);
    parts.push(`
      <div class="chat-group-sec" style="margin-top:8px;">
        <div class="section-hdr"><span>💬 Quick Chats</span><span class="badge">${unassigned.length}</span></div>
        <div class="fork-tree">${
          uRows.length
            ? uRows.map((r) => renderThreadRowHtml(r, st, lenses)).join("")
            : `<div class="muted-label">No matching chats.</div>`
        }</div>
      </div>
    `);
  }

  host.className = "chats-sidebar-tree";
  host.innerHTML = parts.join("");

  if (editingThreadId) {
    const inp = host.querySelector(`[data-rename-input="${CSS.escape(editingThreadId)}"]`);
    if (inp) {
      inp.focus();
      inp.select();
      const commitRename = async () => {
        const tid = inp.dataset.renameInput;
        const nextTitle = inp.value.trim();
        editingThreadId = null;
        if (nextTitle) {
          try {
            await sdk.chat.renameThread(tid, nextTitle);
            showBreadcrumb(`Renamed chat to "${nextTitle}"`);
          } catch (err) {
            showBreadcrumb(`Rename failed: ${err.message}`);
          }
        }
        await sdk.refreshState();
      };
      inp.addEventListener("click", (ev) => ev.stopPropagation());
      inp.addEventListener("keydown", (ev) => {
        ev.stopPropagation();
        if (ev.key === "Enter") {
          ev.preventDefault();
          commitRename();
        } else if (ev.key === "Escape") {
          ev.preventDefault();
          editingThreadId = null;
          renderThreads(sdk.getState() || st);
        }
      });
      inp.addEventListener("blur", () => {
        if (editingThreadId === inp.dataset.renameInput) {
          commitRename();
        }
      });
    }
  }

  host.querySelectorAll("[data-proj-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.dataset.projToggle;
      if (collapsedProjects.has(pid)) collapsedProjects.delete(pid);
      else collapsedProjects.add(pid);
      renderThreads(sdk.getState() || st);
    });
  });

  host.querySelectorAll("[data-proj-new-chat]").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const pid = btn.dataset.projNewChat;
      try {
        const res = await sdk.chat.createThread({ title: "New Chat", projectId: pid, select: true });
        showBreadcrumb(`Started "${res.thread?.title || "New Chat"}" in project`);
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`New chat failed: ${err.message}`);
      }
    });
  });

  host.querySelectorAll("[data-thread-pin]").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const tid = btn.dataset.threadPin;
      const nextPinned = btn.dataset.pinned !== "1";
      await sdk.chat.pinThread(tid, nextPinned);
      showBreadcrumb(nextPinned ? "Pinned conversation" : "Unpinned conversation");
      await sdk.refreshState();
    });
  });

  host.querySelectorAll("[data-thread-rename]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      editingThreadId = btn.dataset.threadRename;
      renderThreads(sdk.getState() || st);
    });
  });

  host.querySelectorAll("[data-thread-fork]").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const tid = btn.dataset.threadFork;
      try {
        const res = await sdk.chat.fork(tid);
        showBreadcrumb(`Forked shared-VRAM thread: ${res.thread?.title}`);
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`Fork failed: ${err.message}`);
      }
    });
  });

  host.querySelectorAll("[data-thread-delete]").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const tid = btn.dataset.threadDelete;
      try {
        await sdk.chat.deleteThread(tid);
        showBreadcrumb("Deleted conversation");
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`Delete failed: ${err.message}`);
      }
    });
  });

  host.querySelectorAll("[data-tid]").forEach((card) => {
    card.addEventListener("click", async () => {
      if (editingThreadId === card.dataset.tid) return;
      try {
        const res = await sdk.chat.selectThread(card.dataset.tid, { restoreContext: true });
        const thr = res?.thread || {};
        const nM = Number(res?.mounted_count || 0);
        const ms = Number(res?.compose_ms || 0).toFixed(1);
        const toks = fmtTokens(res?.total_tokens || 0);
        showBreadcrumb(`Switched to "${thr.title || card.dataset.tid}" · ${nM} brick(s) (${toks} tok) in ${ms} ms${notFound(res, "this conversation")}`);
        window.dispatchEvent(new CustomEvent("kvlink:timetravel-return-live"));
        await sdk.refreshState();
      } catch (err) {
        showBreadcrumb(`Switch failed: ${err.message}`);
      }
    });
  });
}

function renderGuardrails(st) {
  const gs = st.guardrailsSummary || {};
  $("#guardrails-summary").innerHTML = `
    <div><strong>Default mode:</strong> <span class="badge">${esc(gs.default_file_mode || "rw")}</span></div>
    <div>${esc(gs.agent_writes || "")}</div>
    <div><strong>Deny patterns:</strong> <code>${esc((gs.deny_patterns || []).join(", "))}</code></div>
    <div><strong>Deny tags:</strong> <code>${esc((gs.deny_tags || []).join(", "))}</code></div>
    <div><strong>WebMCP auto:</strong> ${(gs.webmcp_policy?.auto || []).length} · <strong>confirm:</strong> ${(gs.webmcp_policy?.confirm || []).length} · <strong>deny:</strong> ${(gs.webmcp_policy?.deny || []).length}</div>
  `;

  const audits = st.recentAudit || [];
  $("#audit-log-list").innerHTML = audits.length
    ? audits
        .slice(-10)
        .reverse()
        .map(
          (a) => `
      <div class="audit-item">
        <span class="badge ${a.decision === "deny" ? "badge-danger" : "badge-emerald"}">${esc(a.decision)}</span>
        <span>${esc(a.event)}</span> · <span>${esc(a.target)}</span>
        <div class="muted-label">${esc(a.reason)}</div>
      </div>
    `
        )
        .join("")
    : `<div class="muted-label">No audit events recorded yet.</div>`;
}

// What the person can choose for a connected server or one of its tools. The values are those of older files.
const MCP_CHOICES = { first: "Ask the first time", confirm: "Ask each time", auto: "Run without asking", deny: "Off" };
const MCP_STATES = { off: "not connected", starting: "starting", dead: "ended, starts again at the next call", failed: "did not start" };

function mcpServerHtml(s) {
  const options = (now, first = "") => first + Object.entries(MCP_CHOICES).map(([v, label]) => `<option value="${v}"${v === now ? " selected" : ""}>${label}</option>`).join("");
  const own = s.tools.filter((t) => t.choice).length, ruled = s.tools.filter((t) => t.rule).length;
  return `
    <div class="brick-card">
      <div class="brick-card-top">
        <span class="brick-title">${esc(s.name)} <span class="badge">${esc(s.transport)}</span></span>
        <span class="badge ${s.connected ? "badge-emerald" : "badge-warn"}">${s.connected ? `${s.tool_count} tools` : esc(MCP_STATES[s.state] || s.state)}</span>
      </div>
      ${s.error && !s.connected ? `<div class="muted-label" style="color:var(--danger);white-space:pre-wrap;overflow-wrap:anywhere;max-height:140px;overflow:auto;" tabindex="0">${esc(s.error)}</div>` : ""}
      ${s.says ? `<div class="muted-label" style="white-space:pre-wrap;overflow-wrap:anywhere;max-height:140px;overflow:auto;" tabindex="0">${esc(s.says)}</div>` : ""}
      <label class="muted-label" style="display:block;margin-top:6px;">Its tools
        <select class="select-compact" data-mcp-policy="${esc(s.id)}">${options(s.default_policy)}</select></label>
      <div class="muted-label">With "Ask the first time" a tool that the server marks as reading runs at once.</div>
      ${ruled ? `<div class="muted-label">Your rules in .kvstudio/guardrails.json (mcp_policy) decide about ${ruled} of its tools, whatever you choose here.</div>` : ""}
      ${s.tools.length ? `<details data-mcp-tools="${esc(s.id)}"><summary class="muted-label">Single tools${own ? ` (${own} with a choice of its own)` : ""}</summary>
        ${s.tools.map((t) => `<label class="muted-label" style="display:flex;justify-content:space-between;gap:6px;margin-top:4px;"><span style="overflow-wrap:anywhere;">${esc(t.raw_name)}${t.reads ? " (reads)" : ""}</span>
          <select class="select-compact" data-mcp-policy="${esc(s.id)}" data-mcp-tool="${esc(t.raw_name)}">${options(t.choice, `<option value="">As the server</option>`)}</select></label>`).join("")}</details>` : ""}
      <label class="muted-label" style="display:block;margin-top:6px;"><input type="checkbox" data-mcp-at-start="${esc(s.id)}"${s.enabled ? " checked" : ""} /> Start with KVDeck</label>
      ${s.enabled && s.left_off ? `<div class="muted-label">You disconnected it, so it stays off until you press Connect.</div>` : ""}
      <div class="brick-card-meta" style="display:flex;gap:4px;flex-wrap:wrap;margin-top:4px;">
        ${s.state === "off" || s.state === "failed" ? "" : `<button type="button" class="btn btn-xs" data-mcp-disconnect="${esc(s.id)}">Disconnect</button>`}
        ${s.connected || s.state === "starting" ? "" : `<button type="button" class="btn btn-xs btn-accent" data-mcp-connect="${esc(s.id)}">Connect</button>`}
        <button type="button" class="btn btn-xs btn-danger" data-mcp-remove="${esc(s.id)}">Remove</button>
      </div>
    </div>`;
}

function renderMcpAndDiscovery(st) {
  const servers = st.mcpServers || [];
  const cntEl = $("#mcp-client-count");
  if (cntEl) cntEl.textContent = `${servers.filter((s) => s.connected).length}/${servers.length}`;

  const srvHost = $("#mcp-servers-list");
  if (srvHost) {
    const html = servers.map(mcpServerHtml).join("") || `<div class="muted-label">No external MCP servers connected yet.</div>`;
    if (srvHost.dataset.shown !== html) { // else an open list closes, and a choice that is just being made is lost, whenever anything happens in Studio
      const open = new Set([...srvHost.querySelectorAll("details[open]")].map((d) => d.dataset.mcpTools));
      srvHost.dataset.shown = html;
      srvHost.innerHTML = html;
      srvHost.querySelectorAll("details").forEach((d) => (d.open = open.has(d.dataset.mcpTools)));
      const on = (what, event, act) => srvHost.querySelectorAll(`[${what}]`).forEach((el) => el.addEventListener(event, async () => {
        try {
          await act(el);
        } catch (err) {
          showBreadcrumb(`That did not work: ${err.message}`);
          srvHost.dataset.shown = "";
        }
        await sdk.refreshState();
      }));
      on("data-mcp-connect", "click", (b) => sdk.mcpClient.connect(b.dataset.mcpConnect));
      on("data-mcp-disconnect", "click", (b) => sdk.mcpClient.disconnect(b.dataset.mcpDisconnect));
      on("data-mcp-remove", "click", (b) => sdk.mcpClient.remove(b.dataset.mcpRemove));
      on("data-mcp-policy", "change", (el) => sdk.mcpClient.setPolicy(el.dataset.mcpPolicy, el.dataset.mcpTool || "", el.value));
      on("data-mcp-at-start", "change", (el) => sdk.mcpClient.atStart(el.dataset.mcpAtStart, el.checked));
    }
  }

  const pd = st.progressiveDiscovery || null;
  const budgetEl = $("#discovery-budget-summary");
  if (budgetEl && pd) {
    budgetEl.textContent = `T0 Directory: ~${pd.compact_tokens}t (${pd.tool_count} tools, ${pd.skill_count} skills, ${pd.extension_tool_count} ext) · saves ~${pd.tokens_saved}t vs flat dump`;
  }

  const srHost = $("#skills-rules-list");
  if (srHost) {
    const sk = st.skillsAndRules || { skills: [], rules: [] };
    const exts = (st.extensions || {}).tools || [];
    const rows = [
      ...(sk.rules || []).map((r) => ({ ...r, kind: "rule" })),
      ...(sk.skills || []).map((s) => ({ ...s, kind: "skill" })),
    ];
    const itemsHtml = rows
      .map(
        (it) => `
      <div class="brick-card">
        <div class="brick-card-top">
          <span class="brick-title">${it.kind === "rule" ? "📜" : "🧩"} ${esc(it.name)}</span>
          ${
            it.mounted
              ? `<span class="badge badge-emerald">Mounted</span>`
              : `<button type="button" class="btn btn-xs btn-accent" data-skill-load="${esc(it.name)}">Load T3</button>`
          }
        </div>
        <div class="muted-label">${esc(it.description || it.summary || it.path)} · ~${esc(it.est_tokens || 64)}t</div>
      </div>
    `
      )
      .join("");
    const extHtml = exts.length
      ? `<div class="muted-label" style="margin-top:4px;">Pi Extensions: ${exts.map((e) => `<code>ext.${esc(e.name)}</code>`).join(", ")}</div>`
      : "";
    srHost.innerHTML = (itemsHtml || `<div class="muted-label">No SKILL.md / AGENTS.md discovered yet.</div>`) + extHtml;

    srHost.querySelectorAll("[data-skill-load]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const res = await sdk.skills.load(btn.dataset.skillLoad, "T3");
        showBreadcrumb(res.ok ? `Mounted ${res.name} into T3` : res.error || "Skill load failed");
        await sdk.refreshState();
      });
    });
  }
}

function renderToolsList(st) {
  const tools = st.webmcpTools || [];
  const host = $("#tools-list");
  host.innerHTML = tools.length
    ? tools
        .map(
          (t) => `
      <div class="brick-card">
        <div class="brick-card-top">
          <span class="brick-title"><code>${esc(t.name)}</code></span>
          <span class="badge ${t.policy_tier === "auto" ? "badge-emerald" : "badge-warn"}">${esc(t.policy_tier)}</span>
        </div>
        <div class="muted-label">${esc(t.description)}</div>
      </div>
    `
        )
        .join("")
    : `<div class="muted-label">No WebMCP tools registered yet.</div>`;
}

// ---------------------------------------------------------------------------
// Center Chat, Context Ribbon & Shell-Chrome Approvals
// ---------------------------------------------------------------------------

function renderContextRibbon(st) {
  const ribbonEl = $("#context-ribbon");
  if (!ribbonEl) return;
  renderSlotRibbon(ribbonEl, st, {
    onSelectSlot({ file }) {
      if (file) {
        activeFilePath = file;
        expandAncestors(file);
        renderFilesList();
        sdk.ui.emitLocal("open_file", { path: file, switchToIde: true });
      } else {
        sdk.ui.openTab("kv_inspector");
      }
    },
  });
}

function renderApprovalsChrome(st) {
  const host = $("#approval-chrome");
  renderApprovals(host, {
    pending: st.pendingApprovals || [],
    yes: st.yesForRun || [],
    hidden: "hidden",
    answer: (a, { approved, forRun, keep }) => sdk.events.resolveApproval(a.id, a.call_id, a.args_sha256, approved, forRun, keep).then(() => sdk.refreshState()),
    askAgain: (runId, reading) => sdk.events.askAgain(runId, reading).then(() => sdk.refreshState()),
  });
}

function renderChatMarkdown(text) {
  const lines = String(text || "").trim().split("\n");
  const out = [];
  let inCode = false;
  let inList = false;

  const fmtInline = (s) =>
    esc(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  for (const raw of lines) {
    if (raw.trim().startsWith("```")) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(inCode ? "</code></pre>" : '<pre tabindex="0"><code>');
      inCode = !inCode;
      continue;
    }
    if (inCode) {
      out.push(esc(raw) + "\n");
      continue;
    }
    const h = raw.match(/^(#{1,4})\s+(.*)$/);
    if (h) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(`<h4>${fmtInline(h[2])}</h4>`);
      continue;
    }
    const li = raw.match(/^\s*[-*]\s+(.*)$/);
    if (li) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${fmtInline(li[1])}</li>`);
      continue;
    }
    if (inList && !raw.trim()) {
      out.push("</ul>");
      inList = false;
    }
    if (raw.trim()) {
      out.push(`<p>${fmtInline(raw)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  if (inCode) out.push("</code></pre>");
  return out.join("");
}

let cachedWelcomeCardEl = null;

let activeChatTurnStreaming = false;

function renderChatHistory(st) {
  if (activeChatTurnStreaming) return;
  const thr = (st.threads || []).find((t) => t.id === st.activeThreadId);
  const turns = thr?.turns || [];
  const host = $("#chat-messages");
  if (!host) return;
  if (!cachedWelcomeCardEl) {
    const initialWelcome = host.querySelector(".welcome-card");
    if (initialWelcome) cachedWelcomeCardEl = initialWelcome;
  }
  if (!turns.length) {
    // Bug #4 fix: never leave stale turns from a previous thread on screen when switching to an empty thread.
    if (host.querySelector(".msg-turn") || !host.querySelector(".welcome-card")) {
      host.innerHTML = "";
      if (cachedWelcomeCardEl) {
        host.appendChild(cachedWelcomeCardEl);
      }
    }
    return;
  }

  host.innerHTML = turns
    .map((t, idx) => {
      const r = t.receipt || {};
      const fs = t.frame_summary || {};
      const nBricks = fs.n_bricks ?? (r.mounted_bricks || []).length;
      const nTools = fs.n_tools ?? (r.tool_events || r.tool_calls || []).length;
      const w0Tag = fs.w0_rev ? `🧠 W0 r${fs.w0_rev}` : "";
      return `
        <div class="msg-turn ${t.paged_out ? "paged-out" : ""}" data-turn-index="${idx}" data-frame-id="${esc(t.id)}">
          <div class="msg-bubble msg-user">
            <div class="msg-user-text">${esc(t.user)}</div>
            <button type="button" class="btn btn-xs msg-edit-rewind-btn" data-edit-rewind="${idx}" title="Rewind to Turn ${idx + 1} and edit this prompt in composer">✎ Edit &amp; Rewind</button>
          </div>
          <div class="msg-bubble msg-assistant">
            <div class="assistant-md">${renderChatMarkdown(t.assistant)}</div>
            ${t.receipt?.stopped ? `<span class="muted-label">Stopped</span>` : ""}
            ${r.answered_by ? `<span class="muted-label">${esc(`${r.answered_by.name} · ${r.answered_by.model}`)}</span>` : ""}
            ${withoutHtml(r.without, t.id)}
            <div class="turn-footer">
              <div class="turn-forensics-meta">
                <span>${r.ttft_ms ? `TTFT ${r.ttft_ms}ms · ` : ""}${r.decode_tps ? `${r.decode_tps} tok/s · ` : ""}${r.completion_tokens || 0}t · max ${r.max_tokens || 65536}${r.cutoff ? " · ⚠ CUTOFF" : ""}</span>
                <div class="turn-forensics-pills">
                  ${nBricks ? `<button type="button" class="turn-pill" data-inspect-frame="${esc(t.id)}" data-inspect-tab="context" title="Inspect frozen KV Context Bus & drift at Turn ${idx + 1}">📦 ${nBricks}b</button>` : ""}
                  ${w0Tag ? `<button type="button" class="turn-pill" data-inspect-frame="${esc(t.id)}" data-inspect-tab="w0" title="Inspect W0 Working Memory diff at Turn ${idx + 1}">${w0Tag}</button>` : ""}
                  ${nTools ? `<button type="button" class="turn-pill" data-inspect-frame="${esc(t.id)}" data-inspect-tab="span" title="Inspect tool calls & <think> at Turn ${idx + 1}">🔧 ${nTools}</button>` : ""}
                </div>
              </div>
              <div class="turn-actions">
                <button type="button" class="btn btn-xs" data-inspect-frame="${esc(t.id)}" data-inspect-tab="context" title="Open DAW Timeline & Time-Travel Inspector at Turn ${idx + 1}">🔍 Inspect</button>
                <button type="button" class="btn btn-xs" data-rewind-turn="${idx}" title="Rewind conversation & KV context back to Turn ${idx + 1} (undoable)">↶ Rewind</button>
                <button type="button" class="btn btn-xs" data-fork-turn="${idx + 1}" title="Fork a shared-VRAM branch from Turn ${idx + 1}">⑂ Fork</button>
                ${!t.paged_out ? `<button type="button" class="btn btn-xs" data-pageout="${esc(t.id)}">☁ Page Out</button>` : `<span class="badge badge-T4">Paged to Vault</span>`}
                <button type="button" class="btn btn-xs" data-saveep="${esc(t.id)}">📦 Episode</button>
              </div>
            </div>
          </div>
        </div>
      `;
    })
    .join("");

  host.querySelectorAll("[data-inspect-frame]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const fid = btn.dataset.inspectFrame;
      const tab = btn.dataset.inspectTab || "context";
      sdk.ui.openTab("timeline");
      window.dispatchEvent(new CustomEvent("kvlink:inspect-turn", { detail: { frameId: fid, tab } }));
    });
  });
  host.querySelectorAll("[data-rewind-turn]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.rewindTurn || 0);
      const res = await sdk.chat.rewindThread(st.activeThreadId, idx, { restoreContext: true });
      showBreadcrumb(`Rewound to Turn ${idx} (undoable with ↶ Undo)`);
      await sdk.refreshState();
    });
  });
  host.querySelectorAll("[data-edit-rewind]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.editRewind || 0);
      const res = await sdk.chat.rewindThread(st.activeThreadId, idx, { restoreContext: true });
      const inp = $("#chat-input");
      if (inp && res?.restored_prompt) {
        inp.value = res.restored_prompt;
        inp.focus();
      }
      showBreadcrumb(`Rewound Turn ${idx + 1} into composer for editing`);
      await sdk.refreshState();
    });
  });
  host.querySelectorAll("[data-fork-turn]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const idx = Number(btn.dataset.forkTurn || 0);
      const res = await sdk.chat.fork(st.activeThreadId, null, { turnIndex: idx });
      showBreadcrumb(`Forked shared-VRAM branch from Turn ${idx}: ${res.thread?.title || ""}`);
      await sdk.refreshState();
    });
  });
  host.querySelectorAll("[data-pageout]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.chat.pageOut(btn.dataset.pageout, false);
      await sdk.refreshState();
    });
  });
  host.querySelectorAll("[data-saveep]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await sdk.chat.pageOut(btn.dataset.saveep, true);
      showBreadcrumb("Saved turn as verbatim Episode in T4 Vault");
      await sdk.refreshState();
    });
  });
  host.scrollTop = host.scrollHeight;
}

let chatAnswerId = null; // the chat answer that is running, for Stop

async function sendChatMessage(explicitMsg = null) {
  const input = $("#chat-input");
  // Without empty lines before and white space behind. The first line keeps its indentation: it may be code.
  const msg = String(explicitMsg !== null ? explicitMsg : input.value || "").replace(/^(?:[^\S\n]*\n)+/, "").trimEnd();
  if (!msg) return;
  if (explicitMsg === null) input.value = "";
  $("#composer-autocomplete").classList.add("hidden");
  window.dispatchEvent(new CustomEvent("kvlink:chat-started", { detail: { msg } }));

  const host = $("#chat-messages");
  const welcome = host.querySelector(".welcome-card");
  if (welcome) {
    if (!cachedWelcomeCardEl) cachedWelcomeCardEl = welcome;
    welcome.remove();
  }

  const turnEl = document.createElement("div");
  turnEl.className = "msg-turn";
  turnEl.innerHTML = `
    <div class="msg-bubble msg-user">${esc(msg)}</div>
    <div class="msg-bubble msg-assistant">
      <details class="think-details hidden"><summary>Thinking trace (<span class="think-count">0</span>t)</summary><div class="think-body"></div></details>
      <div class="assistant-content"><span class="muted-label">Mounting GPU KV bus…</span></div>
      <div class="turn-footer"><span class="stream-meta">Streaming…</span></div>
    </div>
  `;
  host.appendChild(turnEl);
  host.scrollTop = host.scrollHeight;

  const thinkDetails = turnEl.querySelector(".think-details");
  const thinkBody = turnEl.querySelector(".think-body");
  const thinkCount = turnEl.querySelector(".think-count");
  const contentEl = turnEl.querySelector(".assistant-content");
  const metaEl = turnEl.querySelector(".stream-meta");
  let startedContent = false;
  let contentAcc = "";
  let lastThinkTokens = 0;

  activeChatTurnStreaming = true;
  try {
    if (codingAgentCtrl && codingAgentCtrl.isCodingAgentEnabled() && !msg.startsWith("/")) {
      await codingAgentCtrl.runTurn(msg, {
        userBubbleEl: turnEl.querySelector(".msg-user"),
        contentEl,
        metaEl,
        thinkEl: thinkDetails,
      });
      window.dispatchEvent(new CustomEvent("kvlink:chat-done", { detail: { msg, ok: true, codingAgent: true } }));
      return;
    }
    await sdk.chat.send(
      msg,
      {
        named(id) {
          chatAnswerId = id;
          $("#btn-abort-agent")?.classList.toggle("hidden", !id);
        },
        inline_commands(d) {
          const acts = d.actions || [];
          showBreadcrumb(`Inline commands: ${acts.map((a) => `${a.cmd}:${a.target}${a.ok ? "" : ` failed (${a.error || "no reason given"})`}`).join(", ")}`);
          const kqlAct = acts.find((a) => a.cmd === "kql");
          if (kqlAct) {
            if (kqlAct.ok) {
              const preview = JSON.stringify((kqlAct.rows || []).slice(0, 10), null, 2);
              contentEl.innerHTML = `<div class="assistant-md"><p><strong>KQL Result</strong> (${kqlAct.total} rows)</p><pre tabindex="0"><code>${esc(preview)}</code></pre></div>`;
            } else {
              contentEl.textContent = `KQL Error: ${kqlAct.error}`;
            }
          }
          const memAct = acts.find((a) => a.cmd === "mem");
          if (memAct) {
            if (memAct.ok) {
              const hits = Array.isArray(memAct.hits) ? memAct.hits : [];
              const rows = hits
                .map((h) => `<li><code>${esc(h.path)}</code> (L${esc(h.line_start)}–${esc(h.line_end)} · RRF ${Number(h.score || 0).toFixed(4)} · ${(h.channels || []).map(esc).join("+")})${h.matched_symbols?.length ? ` — <code>${esc(h.matched_symbols.slice(0, 3).join(", "))}</code>` : ""}</li>`)
                .join("");
              contentEl.innerHTML = `<div class="assistant-md"><p><strong>Hybrid mem.search</strong> <code>${esc(memAct.target)}</code> (${hits.length} hit(s) · ${esc(memAct.elapsed_ms ?? 0)} ms · ${esc(memAct.total_candidates ?? 0)} indexed)</p>${rows ? `<ul>${rows}</ul>` : `<p>No guardrailed matches.</p>`}</div>`;
            } else {
              contentEl.textContent = `mem.search Error: ${memAct.error}`;
            }
          }
        },
        card_full(d) {
          const row = document.createElement("div");
          row.className = "agent-step-chip is-relief";
          row.innerHTML = `<span>${esc(d.text)}</span> <button type="button" class="btn btn-xs">Undo</button>`;
          row.querySelector("button").addEventListener("click", async (ev) => {
            ev.target.disabled = true;
            const res = await sdk.events.undo(d.undo_event_id).catch(() => null);
            if (res?.ok) row.remove();
          });
          metaEl.after(row);
        },
        mount(d) {
          metaEl.textContent = `Mounted ${fmtTokens(d.total_tokens)}t (${d.total_pages}p) in ${Number(d.compose_ms || 0).toFixed(1)}ms`;
          if (voiceWizardCtrl) voiceWizardCtrl.playEarcon("mount_ok");
        },
        think(d) {
          thinkDetails.classList.remove("hidden");
          thinkBody.textContent += d.delta || "";
          lastThinkTokens = Number(d.tokens || 0);
          thinkCount.textContent = String(lastThinkTokens);
          host.scrollTop = host.scrollHeight;
        },
        content(d) {
          if (!startedContent) {
            startedContent = true;
            contentEl.textContent = "";
          }
          contentAcc += d.delta || "";
          contentEl.textContent = contentAcc;
          host.scrollTop = host.scrollHeight;
        },
        entropy(d) {
          const hVal = d.h_top20 ?? d.h20;
          $("#entropy-pill").textContent = `H20 ${hVal}`;
          if (oscilloscopeCtrl && hVal !== undefined && hVal !== null) {
            oscilloscopeCtrl.pushLiveSample({ h_top20: hVal });
          }
        },
        loop_telemetry(d) {
          updateLoopPill(d);
        },
        tool_call(d) {
          showBreadcrumb(`🤖 Agent invoked ${d.name}(${JSON.stringify(d.arguments)})`);
        },
        error(d) {
          contentEl.textContent = `Error: ${d.error}`;
          if (voiceWizardCtrl) voiceWizardCtrl.playEarcon("error");
        },
        done(d) {
          if (d.inline_only) {
            const kqlAct = (d.actions || []).find((a) => a.cmd === "kql");
            if (kqlAct) {
              metaEl.textContent = kqlAct.ok ? `KQL · ${kqlAct.total} rows` : "KQL error";
            } else {
              contentEl.textContent = "Applied inline KV commands.";
              metaEl.textContent = "Inline KV command applied";
            }
          } else if (contentAcc.trim()) {
            contentEl.classList.add("assistant-md");
            contentEl.innerHTML = renderChatMarkdown(contentAcc);
            if (voiceWizardCtrl && !d.turn?.receipt?.stopped) {
              voiceWizardCtrl.onAssistantDone({ content: contentAcc, thinkTokens: lastThinkTokens });
            }
          }
          const r = d.turn?.receipt;
          if (r) {
            contentEl.insertAdjacentHTML("afterend", withoutHtml(r.without, d.turn.id));
            if (r.kvlink_loop) updateLoopPill(r.kvlink_loop);
            const loopStr = r.p_loop !== null && r.p_loop !== undefined ? ` · p_loop ${Number(r.p_loop).toFixed(2)}` : "";
            metaEl.textContent = `TTFT ${r.ttft_ms}ms · ${r.decode_tps} tok/s · ${r.completion_tokens}t · compose ${r.compose_ms}ms${loopStr}`;
            if (r.stopped) metaEl.textContent = `Stopped · ${metaEl.textContent}`;
            if (r.after_edit?.note) metaEl.textContent = `${r.after_edit.note} ${metaEl.textContent}`;
            if (r.second_reader?.note) metaEl.textContent = `${r.second_reader.note} ${metaEl.textContent}`;
          }
          window.dispatchEvent(new CustomEvent("kvlink:chat-done", { detail: { msg, ok: true, content: contentAcc, receipt: r || null } }));
        },
      },
      {
        enableTools: $("#chk-enable-tools")?.checked,
        model: $("#composer-model-select")?.value || "",
      }
    );
  } catch (err) {
    contentEl.textContent = `Error: ${err.message}`;
    window.dispatchEvent(new CustomEvent("kvlink:chat-done", { detail: { msg, ok: false, error: err?.message || String(err) } }));
  } finally {
    activeChatTurnStreaming = false;
    if (chatAnswerId) $("#btn-abort-agent")?.classList.add("hidden");
    chatAnswerId = null;
  }
}

// ---------------------------------------------------------------------------
// Dynamic Skin Loader (Trusted Module OR Sandboxed Iframe)
// ---------------------------------------------------------------------------

async function mountSkin(skinManifest) {
  if (!skinManifest || loadedSkinId === skinManifest.id) return;
  const hostEl = $("#skin-mount-host");
  const tabbarEl = $("#skin-tabbar");

  if (mountedSkin && typeof mountedSkin.unmount === "function") {
    try {
      mountedSkin.unmount();
    } catch (err) {
      console.error("Skin unmount error:", err);
    }
  }
  if (activeSkinStyleEl) {
    activeSkinStyleEl.remove();
    activeSkinStyleEl = null;
  }
  if (unsubSkinOpenTab) {
    unsubSkinOpenTab();
    unsubSkinOpenTab = null;
  }
  sdk.webmcp.clearSkinTools(loadedSkinId);
  loadedSkinId = skinManifest.id;

  const tabs = skinManifest.slots?.workbench_tabs || skinManifest.tabs || [];
  activeTabId = tabs[0]?.id || "main";
  tabbarEl.innerHTML = tabs
    .map(
      (t, idx) =>
        `<button type="button" role="tab" aria-selected="${idx === 0 ? "true" : "false"}" tabindex="${idx === 0 ? "0" : "-1"}" class="wb-tab ${idx === 0 ? "active" : ""}" data-wb-tab="${esc(t.id)}">${esc(t.icon || "")} ${esc(t.label)}</button>`
    )
    .join("");

  const selectTab = (tabId, { focus = false } = {}) => {
    activeTabId = tabId;
    tabbarEl.querySelectorAll(".wb-tab").forEach((el) => {
      const isAct = el.dataset.wbTab === tabId;
      el.classList.toggle("active", isAct);
      el.setAttribute("aria-selected", isAct ? "true" : "false");
      el.setAttribute("tabindex", isAct ? "0" : "-1");
      if (isAct && focus) el.focus();
    });
    sdk.ui.emitLocal("tab_changed", { tabId });
    window.dispatchEvent(new CustomEvent("kvlink:tab-changed", { detail: { tabId } }));
  };

  const tabButtons = Array.from(tabbarEl.querySelectorAll(".wb-tab"));
  tabButtons.forEach((el, idx) => {
    el.addEventListener("click", () => selectTab(el.dataset.wbTab));
    el.addEventListener("keydown", (ev) => {
      let nextIdx = -1;
      if (ev.key === "ArrowRight") nextIdx = (idx + 1) % tabButtons.length;
      else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (ev.key === "Home") nextIdx = 0;
      else if (ev.key === "End") nextIdx = tabButtons.length - 1;
      if (nextIdx >= 0 && tabButtons[nextIdx]) {
        ev.preventDefault();
        selectTab(tabButtons[nextIdx].dataset.wbTab, { focus: true });
      }
    });
  });

  unsubSkinOpenTab = sdk.ui.onLocal("open_tab", ({ tabId }) => {
    if (document.body.classList.contains("chat-first-mode")) {
      document.body.classList.remove("chat-first-mode");
      document.body.classList.add("brain-telemetry-open");
      const brainBtn = $("#btn-toggle-brain-telemetry");
      if (brainBtn) {
        brainBtn.setAttribute("aria-pressed", "true");
        brainBtn.classList.add("btn-accent");
        brainBtn.textContent = "🧠 Brain: On";
      }
    }
    if (tabs.some((t) => t.id === tabId)) selectTab(tabId);
  });

  // Host-decided trust: external/iframe skins ALWAYS run sandboxed!
  if (skinManifest.trust_mode === "iframe") {
    const entry = `${skinManifest.base_url}/${skinManifest.iframe_entry || "index.html"}`;
    mountedSkin = sdk.iframeHost.mountSandboxedSkin(hostEl, entry, skinManifest, { activeTabId, activeFilePath });
    return;
  }

  // Load scoped skin CSS
  const cssLink = document.createElement("link");
  cssLink.rel = "stylesheet";
  cssLink.href = `${skinManifest.base_url}/styles.css`;
  document.head.appendChild(cssLink);
  activeSkinStyleEl = cssLink;

  hostEl.innerHTML = "";
  const mod = await import(`${skinManifest.base_url}/skin.js`);
  mountedSkin = await mod.mount(sdk, hostEl, { manifest: skinManifest, activeTabId, activeFilePath });
  await sdk.webmcp.flushTools(skinManifest.id);
}

// ---------------------------------------------------------------------------
// Top-Level Boot & Wiring
// ---------------------------------------------------------------------------

/** What the list "Kept by Undo" needs of this page. */
const keptWith = { ...keptCalls, say: (text) => showBreadcrumb(text), changed: () => sdk.refreshState() };

/** A line that stays until one of its buttons is pressed (`StudioKernel.notice_buttons`). */
function renderNoticeBar(notice) {
  const bar = $("#notice-bar");
  if (!bar || bar.dataset.text === (notice?.text || "")) return;
  bar.dataset.text = notice?.text || "";
  bar.classList.toggle("hidden", !notice);
  bar.innerHTML = notice
    ? `<span style="max-height:30vh;overflow:auto;">${esc(notice.text)}</span>
    <span style="display:flex;gap:6px;align-items:center;">
      <button type="button" class="btn btn-xs" style="min-height:44px;min-width:44px;" data-call="${esc(notice.call)}">${esc(notice.button)}</button>
      ${notice.list ? `<button type="button" class="btn btn-xs" style="min-height:44px;min-width:44px;" data-kept>Each file</button>` : ""}
      <button type="button" class="btn btn-xs" style="min-height:44px;min-width:44px;" data-call="${esc(notice.close)}">Close</button>
    </span>`
    : "";
  if (notice?.list) bar.querySelector("[data-kept]").addEventListener("click", () => openKept(keptWith));
  bar.querySelectorAll("[data-call]").forEach((b) =>
    b.addEventListener("click", async () => {
      await sdk.events.call(b.dataset.call).catch((err) => showBreadcrumb(err.message));
      await sdk.refreshState();
    })
  );
}

function renderShell(st) {
  if (!st) return;
  renderNoticeBar((st.notice_buttons || []).find((n) => n.close));
  $("#workspace-pill").textContent = st.workspace_name || "workspace";
  $("#model-note").textContent = st.modelNote || "";
  $("#model-note").classList.toggle("hidden", !st.modelNote);

  const bp = $("#backend-pill");
  const engineCapsule = $("#engine-status-pill");
  const isBackendLive = Boolean(st.adapter?.live);
  if (engineCapsule) {
    engineCapsule.classList.toggle("is-offline", !isBackendLive);
  }
  if (isBackendLive) {
    bp.className = "pill pill-status engine-seg-btn live";
    bp.textContent = `● ${st.adapter.model_id || st.adapter.adapter || "ready"}`;
    bp.title = `${st.adapter.adapter || "backend"} live · ${st.adapter.model_id || "ready"} — click for backend setup`;
  } else {
    const adName = st.adapter?.adapter || "backend";
    bp.className = "pill pill-status engine-seg-btn offline";
    bp.textContent = "○ offline";
    bp.title = `${adName} offline — click for Hardware Quick-Setup Wizard`;
  }
  if (voiceWizardCtrl) {
    voiceWizardCtrl.renderOfflineBanner(st);
  }
  if (configReflectionCtrl) {
    configReflectionCtrl.onStateSync(st);
  }

  const rp = st.runtimeParams || {};
  const dpoWrap = $("#dpo-control-wrap");
  const dpoSlider = $("#dpo-scale-slider");
  const dpoVal = $("#dpo-scale-val");
  const dpoBadge = $("#dpo-mode-badge");
  const hasActiveDpoAdapter = Boolean(
    isBackendLive && (
      rp.dpo_adapter_active ||
      rp.lora_active ||
      rp.dpo_scale_mode === "baked_dpo_v4" ||
      (rp.supports_live_dpo_scale && st.adapter?.adapter && st.adapter.adapter !== "openai_fallback")
    )
  );
  if (dpoWrap) {
    dpoWrap.classList.toggle("hidden", !hasActiveDpoAdapter);
  }
  if (dpoSlider && dpoVal) {
    const val = Number(rp.dpo_scale ?? 0.35);
    dpoSlider.value = val.toFixed(2);
    dpoVal.textContent = val.toFixed(2);
  }
  if (dpoBadge) {
    if (!isBackendLive) {
      dpoBadge.className = "badge hidden";
    } else if (rp.supports_live_dpo_scale) {
      dpoBadge.textContent = "live";
      dpoBadge.className = "badge badge-emerald";
      dpoBadge.title = rp.dpo_scale_note || "Live query adapter scaling supported";
    } else if (rp.dpo_scale_mode === "baked_dpo_v4") {
      dpoBadge.textContent = rp.dpo_scale_note || "baked DPO v4 · s=0.35";
      dpoBadge.className = "badge badge-emerald";
      dpoBadge.title = "Anti-Spiral DPO v4 (scale=0.35) baked cleanly into signed Flare SM120 core (0% runtime overhead)";
    } else {
      dpoBadge.textContent = "baked core · v4 pending";
      dpoBadge.className = "badge badge-warn";
      dpoBadge.title = rp.dpo_scale_note || "Pre-compiled signed Flare CUDA-graph core; live scaling pending v4 export";
    }
  }

  const loopProfSelect = $("#loop-profile-select");
  if (loopProfSelect) {
    const lpObj = rp.loop_detector_profile || { configured: "auto", active: "python" };
    const configured = String(lpObj.configured || "auto");
    const active = String(lpObj.active || "python");
    const shortMap = {
      pooled_multilang: "pooled",
      python: "py",
      "js-ts": "js/ts",
      javascript: "js",
      rust: "rust",
      v1: "v1",
    };
    const autoOpt = loopProfSelect.querySelector('option[value="auto"]');
    if (autoOpt) {
      autoOpt.textContent = `auto (${shortMap[active] || active})`;
    }
    if (loopProfSelect.value !== configured) {
      loopProfSelect.value = configured;
    }
    loopProfSelect.title = `5.25 KiB Per-Language Loop Detector Profile — hot-swapped in <50 µs (configured: ${configured}, active: ${active})`;
  }

  const skins = st.skins || [];
  const skinSelect = $("#skin-select");
  skinSelect.innerHTML = skins
    .map((sk) => {
      const hasTag = String(sk.name || "").toLowerCase().includes("[sandbox]");
      const suffix = sk.trust_mode === "iframe" && !hasTag ? " [sandbox]" : "";
      return `<option value="${esc(sk.id)}" ${sk.id === st.skinId ? "selected" : ""}>${esc(sk.name)}${suffix}</option>`;
    })
    .join("");

  const activeManifest = skins.find((s) => s.id === st.skinId) || skins[0];
  if (activeManifest && activeManifest.id !== loadedSkinId) {
    mountSkin(activeManifest).catch((err) => console.error("Failed to mount skin:", err));
  }

  renderFilesList();
  renderLensesAndBricks(st);
  renderThreads(st);
  renderGuardrails(st);
  renderMcpAndDiscovery(st);
  renderToolsList(st);
  const modelSel = $("#composer-model-select");
  if (modelSel) {
    const mid = st.adapter?.model_id || st.adapter?.default_model || "auto";
    const opts = [mid, ...(st.adapter?.models || [])].filter((v, i, a) => v && a.indexOf(v) === i);
    modelSel.innerHTML = opts.map((m) => `<option value="${esc(m)}" ${m === mid ? "selected" : ""}>${esc(m)}</option>`).join("");
  }
  const activeCoding = (st.activeCodingThreads || []).includes(st.activeThreadId);
  $("#btn-abort-agent")?.classList.toggle("hidden", !activeCoding && !chatAnswerId);
  $("#btn-followup-agent")?.classList.toggle("hidden", !activeCoding);
  renderContextRibbon(st);
  renderApprovalsChrome(st);
  renderChatHistory(st);
  if (codingAgentCtrl) {
    codingAgentCtrl.hydrateFromState(st);
  }
  if (oscilloscopeCtrl) {
    oscilloscopeCtrl.syncFromServerState(st);
  }
  if (st.perfSummary) {
    perfSummary = st.perfSummary;
    renderPerfPill(perfSummary);
    const curInf = Math.max(
      Number(perfSummary.inflight_studio || 0),
      Number(perfSummary.inflight_engine || 0)
    );
    if (curInf !== lastSigkvInflightCount) {
      lastSigkvInflightCount = curInf;
      refreshSigkvPill().catch(() => {});
    }
    if (perfPopoverOpen && perfSnapshot) {
      perfSnapshot.summary = st.perfSummary;
      renderPerfPopover();
    }
  }
}

async function refreshSigkvPill() {
  if (sigkvInFlightPoll) return null;
  sigkvInFlightPoll = true;
  if (sigkvPollTimer) {
    clearTimeout(sigkvPollTimer);
    sigkvPollTimer = null;
  }
  let payload = null;
  try {
    payload = await sdk.sigkv.active();
    updateSigkvTopbarPill($("#sigkv-active-pill"), payload);
    sdk.ui.emitLocal("sigkv_data", payload);
  } catch {
    updateSigkvTopbarPill($("#sigkv-active-pill"), { supported: false, active: [] });
  } finally {
    sigkvInFlightPoll = false;
    const hasActive = Boolean(payload?.supported && Array.isArray(payload.active) && payload.active.length > 0);
    const delayMs = hasActive ? 4000 : 15000;
    sigkvPollTimer = setTimeout(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") {
        sigkvPollTimer = setTimeout(() => refreshSigkvPill().catch(() => {}), 15000);
        return;
      }
      refreshSigkvPill().catch(() => {});
    }, delayMs);
  }
  return payload;
}

function wireEvents() {
  // Left rail tabs (click + ARIA APG ArrowLeft/ArrowRight/Home/End roving tabindex)
  const railTabs = $$(".rail-tab");
  const activateRailTab = (btn, moveFocus = false) => {
    const target = btn.dataset.rail;
    railTabs.forEach((b) => {
      const act = b.dataset.rail === target;
      b.classList.toggle("active", act);
      b.setAttribute("aria-selected", act ? "true" : "false");
      b.setAttribute("tabindex", act ? "0" : "-1");
    });
    $$(".rail-panel").forEach((p) => p.classList.toggle("active", p.dataset.railPanel === target));
    if (target === "guardrails") mountKept($("#kept-by-undo-row"), keptWith).catch((err) => showBreadcrumb(err.message));
    if (moveFocus) btn.focus();
    window.dispatchEvent(new CustomEvent("kvlink:rail-changed", { detail: { railId: target } }));
  };
  railTabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateRailTab(btn, false));
    btn.addEventListener("keydown", (ev) => {
      let next = -1;
      if (ev.key === "ArrowRight") next = (idx + 1) % railTabs.length;
      else if (ev.key === "ArrowLeft") next = (idx - 1 + railTabs.length) % railTabs.length;
      else if (ev.key === "Home") next = 0;
      else if (ev.key === "End") next = railTabs.length - 1;
      if (next !== -1) {
        ev.preventDefault();
        activateRailTab(railTabs[next], true);
      }
    });
  });

  $("#file-filter")?.addEventListener("input", () => loadFilesList());
  $("#btn-refresh-files")?.addEventListener("click", () => loadFilesList());
  $("#btn-expand-all")?.addEventListener("click", () => {
    const tree = buildFileTree(cachedFiles, new Map());
    for (const d of collectAllDirPaths(tree)) expandedDirs.add(d);
    renderFilesList();
  });
  $("#btn-collapse-all")?.addEventListener("click", () => {
    expandedDirs.clear();
    renderFilesList();
  });
  sdk.ui.onLocal("unsaved_files", ({ paths }) => {
    unsavedFiles = paths;
    renderFilesList();
  });
  sdk.ui.onLocal("open_file", async ({ path, switchToIde }) => {
    if (path && path !== activeFilePath) {
      activeFilePath = path;
      expandAncestors(path);
      renderFilesList();
    }
    if (path && switchToIde && loadedSkinId !== "code_ide") {
      try {
        await sdk.skins.switchTo("code_ide");
        const st = await sdk.refreshState();
        const ideManifest = (st?.skins || []).find((s) => s.id === "code_ide");
        if (ideManifest && loadedSkinId !== "code_ide") {
          await mountSkin(ideManifest);
        }
        sdk.ui.emitLocal("open_file", { path });
      } catch (err) {
        showBreadcrumb(`Failed to open in Code IDE: ${err.message}`);
      }
    }
  });

  sdk.ui.onLocal("toast", ({ message }) => {
    if (message) showBreadcrumb(message);
  });

  $("#lens-select")?.addEventListener("change", async (ev) => {
    await sdk.lenses.activate(ev.target.value);
    await sdk.refreshState();
  });

  $("#skin-select")?.addEventListener("change", async (ev) => {
    await sdk.skins.switchTo(ev.target.value);
    await sdk.refreshState();
  });

  // 7-Theme Color Selector (5 standard + 2 AAA high-contrast, persisted in localStorage, default "sage-light")
  const VALID_THEMES = new Set(["sage-light", "evergreen-dark", "midnight", "archmage-dark", "manila", "hc-dark", "hc-light"]);
  const themeSelect = $("#theme-select");
  const applyStudioTheme = (rawTheme, { persist = true, broadcast = true } = {}) => {
    const normalized = rawTheme === "archmage" ? "archmage-dark" : rawTheme;
    const theme = VALID_THEMES.has(normalized) ? normalized : "sage-light";
    document.documentElement.dataset.theme = theme;
    if (themeSelect && themeSelect.value !== theme) {
      themeSelect.value = theme;
    }
    const a11yThemeSel = $("#a11y-theme-preset");
    if (a11yThemeSel && a11yThemeSel.value !== theme) {
      a11yThemeSel.value = theme;
    }
    if (persist) {
      try {
        localStorage.setItem("kvlink-studio-theme", theme);
      } catch {
        // Ignore storage errors in private/restricted contexts
      }
    }
    renderPerfPill();
    if (perfPopoverOpen) renderPerfPopover();
    if (broadcast) {
      sdk.ui.emitLocal("theme_changed", { theme });
      announceLive(`Theme switched to ${theme}`);
    }
  };
  applyThemeFn = applyStudioTheme;
  applyStudioTheme(document.documentElement.dataset.theme || "sage-light", { persist: false, broadcast: false });
  themeSelect?.addEventListener("change", (ev) => {
    applyStudioTheme(ev.target.value, { persist: true, broadcast: true });
  });
  wireA11yDrawer(applyStudioTheme);

  const dpoSlider = $("#dpo-scale-slider");
  const dpoVal = $("#dpo-scale-val");
  dpoSlider?.addEventListener("input", () => {
    if (dpoVal) dpoVal.textContent = Number(dpoSlider.value).toFixed(2);
  });
  dpoSlider?.addEventListener("change", async () => {
    const val = Number(dpoSlider.value);
    try {
      const res = await sdk.runtime.updateParams({ dpo_scale: val });
      const note = res.runtime_params?.supports_live_dpo_scale ? "live applied" : "stored (baked core · v4 pending)";
      showBreadcrumb(`DPO scale → ${val.toFixed(2)} (${note} · 0 brick invalidation)`);
    } catch (err) {
      showBreadcrumb(`DPO scale error: ${err.message}`);
    }
  });

  $("#loop-profile-select")?.addEventListener("change", async (ev) => {
    const prof = ev.target.value;
    try {
      const res = await sdk.runtime.updateParams({ loop_detector_profile: prof });
      const lp = res.runtime_params?.loop_detector_profile || { configured: prof, active: prof };
      showBreadcrumb(`5.25 KiB Loop Detector Profile → ${lp.configured} (active: ${lp.active} · <50 µs hot-swap)`);
      await sdk.refreshState();
    } catch (err) {
      showBreadcrumb(`Loop detector profile error: ${err.message}`);
    }
  });

  $("#btn-sync-kv")?.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    try {
      const res = await sdk.kv.sync();
      showBreadcrumb(`Synced ${res.total_pages} pages (${fmtTokens(res.total_tokens)}t) in ${res.compose_ms}ms`);
    } catch (err) {
      showBreadcrumb(`KV Sync error: ${err.message}`);
    }
  });

  $("#btn-exit-timeline-focus")?.addEventListener("click", () => {
    document.body.classList.remove("timeline-focus-mode");
    window.dispatchEvent(new CustomEvent("kvlink:timeline-focus-changed", { detail: { active: false } }));
  });

  $("#btn-undo")?.addEventListener("click", async () => {
    const res = await sdk.events.undo();
    showBreadcrumb(res.ok ? `Undid: ${res.label}` : res.error);
    await sdk.refreshState();
  });

  $("#btn-new-chat")?.addEventListener("click", async () => {
    const st = sdk.getState();
    const res = await sdk.chat.createThread({
      title: "New Chat",
      projectId: st?.activeLens?.id || null,
      select: true,
    });
    showBreadcrumb(`Started "${res.thread?.title || "New Chat"}"`);
    await sdk.refreshState();
  });

  $("#btn-new-project")?.addEventListener("click", () => {
    $("#btn-new-lens")?.click();
  });

  $("#chat-search-input")?.addEventListener("input", (ev) => {
    chatSearchQuery = ev.target.value || "";
    renderThreads(sdk.getState() || {});
  });

  $("#btn-fork-thread")?.addEventListener("click", async () => {
    const res = await sdk.chat.fork();
    showBreadcrumb(`Forked shared-VRAM thread: ${res.thread?.title}`);
    await sdk.refreshState();
  });

  $("#mcp-add-server-form")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const name = ($("#mcp-srv-name")?.value || "").trim();
    const transport = $("#mcp-srv-transport")?.value || "stdio";
    const policy = $("#mcp-srv-policy")?.value || "first";
    const target = ($("#mcp-srv-target")?.value || "").trim();
    if (!name || !target) {
      showBreadcrumb("Enter both MCP server name and command/URL");
      return;
    }
    try {
      const payload = {
        name,
        transport,
        default_policy: policy,
        auto_connect: true,
        ...(transport === "stdio" ? { command: target } : { url: target }),
      };
      const res = await sdk.mcpClient.addServer(payload);
      $("#mcp-srv-name").value = "";
      $("#mcp-srv-target").value = "";
      showBreadcrumb(
        res?.server?.connected
          ? `Connected MCP server "${name}" (${res.server.tool_count} tools)`
          : res?.server?.state === "starting" ? `MCP server "${name}" is still starting` : `Saved MCP server "${name}" (${res?.server?.error || "disconnected"})`
      );
      await sdk.refreshState();
    } catch (err) {
      showBreadcrumb(`MCP server add failed: ${err.message}`);
    }
  });

  $("#btn-reload-extensions")?.addEventListener("click", async () => {
    try {
      const res = await sdk.skills.reloadExtensions();
      showBreadcrumb(`Reloaded ${(res.loaded || []).length} extension(s) · ${(res.tools || []).length} tool(s)`);
      await sdk.refreshState();
    } catch (err) {
      showBreadcrumb(`Extension reload failed: ${err.message}`);
    }
  });

  $("#btn-run-scout")?.addEventListener("click", async () => {
    const inp = $("#chat-input");
    const task = (inp?.value || "").trim();
    showBreadcrumb("🔭 Running transient KV-Remix Blind-Spot Scout across unmounted files…");
    try {
      const res = await sdk.scouts.runBlindspot({ task });
      showBreadcrumb(`🔭 ${res.summary || "Blind-Spot Scout complete"} — opened in DAW Timeline`);
      sdk.ui.openTab("timeline");
      await sdk.refreshState();
    } catch (err) {
      showBreadcrumb(`Blind-Spot Scout failed: ${err.message}`);
    }
  });

  $("#btn-abort-agent")?.addEventListener("click", async () => {
    try {
      if (chatAnswerId) {
        const res = await sdk.chat.stop(chatAnswerId);
        showBreadcrumb(res.running ? "Stopped. One step could not be interrupted and is still ending." : "Stopped");
        return;
      }
      await sdk.agentControl.abort(sdk.getState()?.activeThreadId);
      showBreadcrumb("⏹ Requested clean abort of coding agent");
    } catch (err) {
      showBreadcrumb(`Abort failed: ${err.message}`);
    }
  });

  $("#btn-followup-agent")?.addEventListener("click", async () => {
    const inp = $("#chat-input");
    const msg = (inp?.value || "").trim();
    if (!msg) return;
    try {
      const res = await sdk.agentControl.followUp(msg, sdk.getState()?.activeThreadId);
      inp.value = "";
      showBreadcrumb(`↪ Queued follow-up (#${res.queue_depth || 1})`);
    } catch (err) {
      showBreadcrumb(`Follow-up queue failed: ${err.message}`);
    }
  });

  $("#btn-tt-open-timeline")?.addEventListener("click", () => {
    sdk.ui.openTab("timeline");
  });
  $("#btn-tt-return-live")?.addEventListener("click", () => {
    window.dispatchEvent(new CustomEvent("kvlink:timetravel-return-live"));
  });
  window.addEventListener("kvlink:timetravel-state", (ev) => {
    const d = ev?.detail || {};
    const banner = $("#timetravel-banner");
    const txt = $("#timetravel-banner-text");
    if (!banner || !txt) return;
    if (d.active) {
      banner.classList.remove("hidden");
      txt.textContent = `🕰 Inspecting Turn ${Number(d.turnIndex || 0) + 1} · Live state is at Turn ${Number(d.totalTurns || 0)}`;
    } else {
      banner.classList.add("hidden");
    }
  });

  $("#btn-new-lens")?.addEventListener("click", async () => {
    const name = await openPromptDialog({
      title: "New Context Lens",
      label: "Lens name",
      placeholder: "e.g. Architecture Review",
      confirmLabel: "Create Lens",
    });
    if (!name) return;
    const id = name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
    const st = sdk.getState();
    const lenses = st?.lenses || [];
    const own = lenses.find((l) => l.name === name && l.id.startsWith(id || "lens_"))?.id; // saved before: this is the new state of it
    const taken = lenses.some((l) => l.id === id); // "A-B" and "A B" would be one lens
    await sdk.lenses.save({
      id: own || (!id || taken ? `${id || "lens"}_${Date.now()}` : id),
      name,
      mounted_ids: (st?.activeBricks || []).filter((b) => b.tier === "T1").map((b) => b.id),
      hot_id: (st?.activeBricks || []).find((b) => b.tier === "T2")?.id || null,
    });
    await sdk.refreshState();
  });

  $("#btn-save-snapshot")?.addEventListener("click", () => {
    saveNamedSnapshot();
  });

  $("#btn-cmd-palette")?.addEventListener("click", () => {
    toggleCommandPalette();
  });

  $("#cmd-palette-overlay")?.addEventListener("click", (ev) => {
    if (ev.target === $("#cmd-palette-overlay")) {
      closeCommandPalette();
    }
  });

  $("#cmd-palette-input")?.addEventListener("input", (ev) => {
    cmdPaletteQuery = ev.target.value || "";
    cmdPaletteActiveIdx = 0;
    renderCommandPalette();
  });

  $("#cmd-palette-input")?.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      if (cmdPaletteItems.length) {
        cmdPaletteActiveIdx = (cmdPaletteActiveIdx + 1) % cmdPaletteItems.length;
        updateCommandPaletteHighlight();
      }
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      if (cmdPaletteItems.length) {
        cmdPaletteActiveIdx = (cmdPaletteActiveIdx - 1 + cmdPaletteItems.length) % cmdPaletteItems.length;
        updateCommandPaletteHighlight();
      }
    } else if (ev.key === "Enter") {
      ev.preventDefault();
      const item = cmdPaletteItems[cmdPaletteActiveIdx];
      if (item) {
        executePaletteItem(item, { shiftKey: ev.shiftKey });
      }
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      closeCommandPalette();
    }
  });

  $("#btn-add-guard-rule")?.addEventListener("click", async () => {
    const pat = ($("#guard-pattern")?.value || "").trim();
    const mode = $("#guard-mode")?.value || "deny";
    if (!pat) return;
    const g = await sdk.guardrails.get();
    const pol = g.policy || {};
    pol.rules = [...(pol.rules || []), { pattern: pat, mode, reason: "Added via Studio UI" }];
    await sdk.guardrails.update(pol);
    $("#guard-pattern").value = "";
    showBreadcrumb(`Guardrail added: ${pat} → ${mode}`);
    await sdk.refreshState();
    await loadFilesList();
  });

  $("#context-ribbon")?.addEventListener("click", (ev) => {
    if (ev.target && ev.target.closest && ev.target.closest("#btn-sync-kv")) return;
    sdk.ui.openTab("kv_inspector");
  });
  $("#context-ribbon")?.addEventListener("keydown", (ev) => {
    if (ev.target && ev.target.closest && ev.target.closest("button")) return;
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      sdk.ui.openTab("kv_inspector");
    }
  });

  // Composer submit & @file autocomplete (honors Accessibility sendKey: enter vs ctrl+enter)
  const input = $("#chat-input");
  input?.addEventListener("keydown", (ev) => {
    const prefs = loadA11yPrefs();
    const wantCtrl = prefs.sendKey === "ctrl+enter";
    if (ev.key === "Enter") {
      if (wantCtrl ? (ev.ctrlKey || ev.metaKey) : !ev.shiftKey) {
        ev.preventDefault();
        sendChatMessage();
      }
    }
  });

  input?.addEventListener("input", () => {
    const val = input.value;
    const m = val.match(/@("[^"\n]*|[a-zA-Z0-9_./-]*)$/);
    const pop = $("#composer-autocomplete");
    if (!m) {
      pop.classList.add("hidden");
      return;
    }
    const q = m[1].replace(/^"/, "").toLowerCase();
    const matches = cachedFiles.filter((f) => f.path.toLowerCase().includes(q)).slice(0, 8);
    if (!matches.length) {
      pop.classList.add("hidden");
      return;
    }
    pop.classList.remove("hidden");
    pop.innerHTML = matches
      .map((f) => `<div class="ac-item" role="option" tabindex="0" data-ac="${esc(f.path)}"><span>@${esc(f.path)}</span><span class="muted-label">${f.est_tokens}t</span></div>`)
      .join("");
    pop.querySelectorAll(".ac-item").forEach((el) => {
      const pick = () => {
        const name = el.dataset.ac; // one with blanks needs quotes, or only its first word would count
        input.value = `${val.slice(0, m.index)}@${/\s/.test(name) ? `"${name}"` : name} `;
        pop.classList.add("hidden");
        input.focus();
      };
      el.addEventListener("click", pick);
      el.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          pick();
        } else if (ev.key === "Escape") {
          pop.classList.add("hidden");
          input.focus();
        }
      });
    });
  });

  $("#btn-send-chat")?.addEventListener("click", () => sendChatMessage());

  sdk.ui.onLocal("webmcp_executed", ({ name, arguments: args }) => {
    showBreadcrumb(`🤖 Agent piloted ${name}(${JSON.stringify(args)})`);
  });

  if ($("#chat-messages")) wireWithout($("#chat-messages"), (files) => sdk.events.bringBack(files));
  sdk.onEvent("card_full", (d) => showBreadcrumb(d.text, d.undo_event_id));

  sdk.onEvent("ttl_evicted", (d) => {
    showBreadcrumb(`TTL auto-paged ${(d.evicted_ids || []).length} ephemeral T3 brick(s) to Vault`);
  });

  // Topbar Performance Monitor Pill + Popover toggle & outside/Escape close
  $("#sigkv-active-pill")?.addEventListener("click", async () => {
    await ensureCodeIdeTab("kv_inspector");
    setTimeout(() => sdk.ui.emitLocal("sigkv_focus", {}), 30);
  });

  sdk.ui.onLocal("sigkv_data", (payload) => {
    updateSigkvTopbarPill($("#sigkv-active-pill"), payload);
  });

  sdk.onEvent("sigkv_hotswap", () => {
    refreshSigkvPill().catch(() => {});
  });

  $("#perf-meter-btn")?.addEventListener("click", (ev) => {
    ev.stopPropagation();
    perfPopoverOpen = !perfPopoverOpen;
    renderPerfPill();
    if (perfPopoverOpen) {
      renderPerfPopover();
      loadPerfSnapshot();
    } else {
      renderPerfPopover();
    }
  });

  document.addEventListener("click", (ev) => {
    if (!perfPopoverOpen) return;
    if (ev.target.closest(".perf-anchor")) return;
    perfPopoverOpen = false;
    renderPerfPill();
    renderPerfPopover();
  });

  document.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
      const otherModalOpen =
        !$("#a11y-drawer-overlay")?.classList.contains("hidden") ||
        !$("#config-drawer-overlay")?.classList.contains("hidden") ||
        !$("#challenge-drawer-overlay")?.classList.contains("hidden") ||
        !$("#studio-prompt-overlay")?.classList.contains("hidden") ||
        !$("#tutorial-hub-overlay")?.classList.contains("hidden") ||
        !$("#tutorial-complete-overlay")?.classList.contains("hidden");
      if (otherModalOpen && !cmdPaletteOpen) return;
      ev.preventDefault();
      toggleCommandPalette();
      return;
    }
    if (cmdPaletteOpen) {
      if (ev.key === "Escape") {
        ev.preventDefault();
        closeCommandPalette();
      } else if (ev.key === "ArrowDown" && document.activeElement !== $("#cmd-palette-input")) {
        ev.preventDefault();
        if (cmdPaletteItems.length) {
          cmdPaletteActiveIdx = (cmdPaletteActiveIdx + 1) % cmdPaletteItems.length;
          updateCommandPaletteHighlight();
        }
      } else if (ev.key === "ArrowUp" && document.activeElement !== $("#cmd-palette-input")) {
        ev.preventDefault();
        if (cmdPaletteItems.length) {
          cmdPaletteActiveIdx = (cmdPaletteActiveIdx - 1 + cmdPaletteItems.length) % cmdPaletteItems.length;
          updateCommandPaletteHighlight();
        }
      } else if (ev.key === "Enter" && document.activeElement !== $("#cmd-palette-input")) {
        ev.preventDefault();
        const item = cmdPaletteItems[cmdPaletteActiveIdx];
        if (item) executePaletteItem(item, { shiftKey: ev.shiftKey });
      }
      return;
    }
    if (ev.key === "Escape" && perfPopoverOpen) {
      perfPopoverOpen = false;
      renderPerfPill();
      renderPerfPopover();
      $("#perf-meter-btn")?.focus();
    }
  });

  sdk.onEvent("perf_sample", handlePerfSampleEvent);

  // Wave 1: Initialize Reasoning Oscilloscope & Left-Rail W0 Working Memory controllers
  oscilloscopeCtrl = createOscilloscopeController(sdk, {
    pillEl: $("#loop-pill"),
    popoverEl: $("#loop-osc-popover"),
    showBreadcrumb,
  });
  w0RailCtrl = createW0RailController(sdk, $("#w0-memory-rail-card"), {
    showBreadcrumb,
  });
  codingAgentCtrl = createCodingAgentController({
    sdk,
    toggleRootEl: $("#context-mode-toggle"),
    agentChkEl: $("#chk-coding-agent"),
    ribbonEl: $("#context-ribbon"),
    onStatusBanner: showBreadcrumb,
    openPrompt: ({ title, label, defaultValue }) =>
      Promise.resolve(window.prompt(`${title}\n${label}`, defaultValue || "")),
    renderMarkdown: renderChatMarkdown,
    refreshState: async () => {
      const st = await sdk.refreshState();
      if (st) renderShell(st);
    },
  });
  sdk.onEvent("loop_telemetry", (d) => {
    oscilloscopeCtrl?.pushLiveSample(d);
  });
  sdk.onEvent("memory_diff", (d) => {
    if (d?.snapshot) w0RailCtrl?.render(d.snapshot);
  });
}

// ---------------------------------------------------------------------------
// Instant Keyboard Command Palette (Ctrl+K / Cmd+K)
// ---------------------------------------------------------------------------

function fuzzyScore(query, text) {
  const q = String(query || "").trim().toLowerCase();
  if (!q) return 1;
  const t = String(text || "").toLowerCase();
  if (!t) return 0;

  const subIdx = t.indexOf(q);
  if (subIdx >= 0) {
    const boundaryBonus = subIdx === 0 || "/._- ".includes(t[subIdx - 1]) ? 30 : 0;
    return 100 + boundaryBonus - subIdx * 0.25;
  }

  let qi = 0;
  let score = 0;
  let streak = 0;
  let firstMatch = -1;
  for (let ti = 0; ti < t.length && qi < q.length; ti++) {
    if (t[ti] === q[qi]) {
      if (firstMatch < 0) firstMatch = ti;
      streak += 1;
      const boundary = ti === 0 || "/._- ".includes(t[ti - 1]) ? 6 : 0;
      score += 4 + streak * 2 + boundary;
      qi += 1;
    } else {
      streak = 0;
    }
  }
  if (qi < q.length) return 0;
  return Math.max(1, score - firstMatch * 0.2 - (t.length - q.length) * 0.05);
}

async function ensureCodeIdeTab(tabId) {
  if (loadedSkinId !== "code_ide") {
    await sdk.skins.switchTo("code_ide");
    const st = await sdk.refreshState();
    const ideManifest = (st?.skins || []).find((s) => s.id === "code_ide");
    if (ideManifest && loadedSkinId !== "code_ide") {
      await mountSkin(ideManifest);
    }
  }
  sdk.ui.openTab(tabId);
}

async function runKqlPresetFromPalette(label, kql) {
  await ensureCodeIdeTab("kv_inspector");
  const kqlInput = $("#kql-input");
  const kqlRunBtn = $("#kql-run-btn");
  if (kqlInput && kqlRunBtn) {
    kqlInput.value = kql;
    kqlRunBtn.click();
    showBreadcrumb(`KQL Preset: ${label}`);
  } else {
    const res = await sdk.catalog.query({ kql });
    showBreadcrumb(`KQL (${label}): ${res.total || 0} row(s)`);
  }
}

const PALETTE_THEMES = [
  { id: "sage-light", title: "Sage Light", sub: "Default daylight sage palette" },
  { id: "evergreen-dark", title: "Evergreen Dark", sub: "Deep forest low-glare dark mode" },
  { id: "midnight", title: "Midnight", sub: "Slate blue high-contrast dark mode" },
  { id: "archmage-dark", title: "Archmage Dark", sub: "Moonlit cobalt, cyan & lantern amber penguin palette" },
  { id: "manila", title: "Manila Paper", sub: "Warm editorial paper light mode" },
  { id: "hc-dark", title: "High Contrast Dark (AAA)", sub: "WCAG AAA >=7:1 high-contrast dark theme" },
  { id: "hc-light", title: "High Contrast Light (AAA)", sub: "WCAG AAA >=7:1 high-contrast light theme" },
];

const PALETTE_KQL_PRESETS = [
  {
    id: "kql_bench_0cut",
    title: "Benchmarks (0 Cutoffs)",
    kql: "from:benchmarks | where cutoffs == 0 | sort -pass_rate | top 15",
  },
  {
    id: "kql_phaseA",
    title: "Phase A / Swarms",
    kql: "from:benchmarks | where suite in (phaseA_factorial, featurebench, terminal_bench, swebench_ood28) | sort -pass_rate | top 20",
  },
  {
    id: "kql_active_warm",
    title: "Active & Warm KV",
    kql: "residency:vram_active,vram_warm,ram_warm,nvme_cold | sort -tokens",
  },
  {
    id: "kql_exp_f3_kvb3",
    title: "Exp F3 / KVB3 I/O / Arch #2",
    kql: "from:benchmarks | where suite in (exp_f3_canon_primer, kvb3_io_bench, arch2_dense_transfer, shadow_curator_replay) | sort -pass_rate | top 20",
  },
  {
    id: "kql_stats_arm",
    title: "Stats by Arm",
    kql: "from:benchmarks | stats avg(mean_gen), max(max_gen), count() by arm",
  },
];

function buildCommandPaletteItems(rawQuery) {
  const q = String(rawQuery || "").trim();
  const st = sdk.getState() || {};
  const currentTheme = document.documentElement?.dataset?.theme || "sage-light";
  const mountedByPath = new Map((st.activeBricks || []).filter((b) => b.file).map((b) => [b.file, b]));

  const groups = [];
  const memPrefixMatch = q.match(/^(?:mem|search):\s*(.*)$/i);
  if (memPrefixMatch) {
    const mq = memPrefixMatch[1].trim();
    groups.push({
      category: "Hybrid GraphRAG Search (mem.search)",
      items: [
        {
          id: "mem_search_run",
          icon: "🔍",
          title: mq ? `Hybrid mem.search: "${mq}"` : "Open Hybrid mem.search (FTS5 + 1-hop PPR)",
          sub: "Exact + 5-arg FTS5 bm25 + Hub-Normalized 1-hop PPR · Stage to RAM Headroom (0 Attn)",
          badge: "mem.search",
          badgeCls: "badge-T1",
          run: () => {
            ensureCodeIdeTab("kv_inspector");
            setTimeout(() => sdk.ui.emitLocal("mem_search_open", { query: mq }), 30);
          },
        },
      ],
    });
  }

  const pushScored = (category, candidates, limit) => {
    const scored = [];
    for (const c of candidates) {
      const hay = `${c.title} ${c.sub || ""} ${c.keywords || ""}`;
      const sc = fuzzyScore(q, hay);
      if (sc > 0) scored.push({ ...c, category, _score: sc });
    }
    if (q) scored.sort((a, b) => b._score - a._score);
    const sliced = limit ? scored.slice(0, limit) : scored;
    if (sliced.length) groups.push({ category, items: sliced });
  };

  // 1. Quick Actions
  pushScored("Quick Actions", [
    {
      id: "act_save_snap",
      icon: "📸",
      title: "Save Context Snapshot",
      sub: "Persist active mounted KV bricks to named snapshot",
      keywords: "snapshot capture save context bus",
      run: () => saveNamedSnapshot(),
    },
    {
      id: "act_fork_thread",
      icon: "⑂",
      title: "Fork Current Thread",
      sub: "Branch a zero-copy shared-VRAM conversation thread",
      keywords: "thread branch fork conversation",
      run: async () => {
        const res = await sdk.chat.fork();
        showBreadcrumb(`Forked shared-VRAM thread: ${res.thread?.title}`);
        await sdk.refreshState();
      },
    },
    {
      id: "act_toggle_perf",
      icon: "⚡",
      title: "Toggle Performance Telemetry",
      sub: "Open or close live KVDeck, Indexing, Decode & DMA charts",
      keywords: "perf telemetry speed metrics charts",
      run: () => {
        perfPopoverOpen = !perfPopoverOpen;
        renderPerfPill();
        renderPerfPopover();
        if (perfPopoverOpen) loadPerfSnapshot();
      },
    },
    {
      id: "act_undo",
      icon: "↶",
      title: "Undo Last Action",
      sub: "Revert the latest undoable StudioEvent",
      keywords: "undo revert history",
      run: async () => {
        const res = await sdk.events.undo();
        showBreadcrumb(res.ok ? `Undid: ${res.label}` : res.error);
        await sdk.refreshState();
      },
    },
    {
      id: "act_kept_by_undo",
      icon: "↶",
      title: "Kept by Undo",
      sub: "Every text that Undo took away. Bring one back, save it somewhere else, or empty the list",
      keywords: "undo kept bring back restore recover lost file empty settings",
      run: () => openKept(keptWith),
    },
    {
      id: "act_sync_kv",
      icon: "⚡",
      title: "Sync GPU KV",
      sub: "Extract & mount active bricks onto GPU KV bus",
      keywords: "sync gpu kv bus mount extract",
      run: async () => {
        const res = await sdk.kv.sync();
        showBreadcrumb(`Synced ${res.total_pages} pages (${fmtTokens(res.total_tokens)}t) in ${res.compose_ms}ms`);
      },
    },
    {
      id: "act_open_config",
      icon: "⚙",
      title: "Open Runtime Config & Flare Presets",
      sub: "Keystone-KVB (A9-Prod), Lightning-5M, Compose Mode, .kvcore/, Flare C8 & Reflection",
      keywords: "config settings presets flare c8 router confidence gate reflection wrap keystone lightning kvcore",
      run: () => configReflectionCtrl?.openConfigDrawer(),
    },
    {
      id: "act_open_keystone_compose",
      icon: "⚓",
      title: "Configure Keystone-KVB, gamma_gdn & Compose Mode",
      sub: "A9-Prod AutoBoost (τ=0.05), Bayram NoPE exclusion, BOS-in-R, γ_gdn 1.0/0.5, sym_norm vs decay_blend",
      keywords: "keystone autoboost gamma_gdn compose sym_norm decay_blend bayram nope bos a9-prod",
      run: () => configReflectionCtrl?.openConfigDrawer("keystone"),
    },
    {
      id: "act_open_lightning_5m",
      icon: "⚡",
      title: "Configure Lightning-5M Sparse Paging (5M Tier)",
      sub: "Opt-in 5M-token tier (5.96 GiB FP8, top_k_pages, brick_gap, k_cand, 0-overhead bypass)",
      keywords: "lightning 5m sparse paging top_k_pages brick_gap k_cand mrope fp8 vram",
      run: () => configReflectionCtrl?.openConfigDrawer("lightning"),
    },
    {
      id: "act_open_kvcore_switcher",
      icon: "🧬",
      title: "Switch .kvcore/ Portable Memory Core",
      sub: "Starter bundles, SHA-256 verification, B10 cascading tombstones & VoE α=0 dead-zone",
      keywords: "kvcore memory core soul starter sha256 tombstone b10 voe deadzone",
      run: () => configReflectionCtrl?.openConfigDrawer("kvcore"),
    },
    {
      id: "act_open_kvcore_wizard",
      icon: "✨",
      title: "Launch 60-Second .kvcore/ Setup Wizard",
      sub: "Compile a deterministic 4-layer .kvcore/ starter with persona, memory rules & cast visibility",
      keywords: "wizard 60s kvcore soul starter cast epistemic compile",
      run: () => chimeraChatUxCtrl?.openKvCoreWizard(),
    },
    {
      id: "act_run_shy_sleep_consolidate",
      icon: "🌙",
      title: "Run SHY Sleep Consolidation",
      sub: "Decay stale HippocampalIndex salience and refresh active .kvcore/ episodic memory",
      keywords: "shy sleep consolidate salience decay memory episodic soul",
      run: () => chimeraChatUxCtrl?.runSleepConsolidate(),
    },
    {
      id: "act_toggle_brain_telemetry",
      icon: "🧠",
      title: "Toggle Brain / Telemetry Workbench (9 Visualizers)",
      sub: "Switch between Chat-First default layout and the 9 KV/Telemetry visualizers",
      keywords: "brain telemetry visualizers chat-first workbench toggle",
      run: () => chimeraChatUxCtrl?.setBrainTelemetryOpen(!chimeraChatUxCtrl?.isBrainTelemetryOpen()),
    },
    {
      id: "act_open_spatial_lens",
      icon: "🧊",
      title: "Open 3D KV Bus (spatial_lens)",
      sub: "Lazy 0%-idle-GPU 3D KV bus visualizer modal",
      keywords: "3d bus spatial_lens spatial lens webgl visualizer",
      run: () => chimeraChatUxCtrl?.openSpatialLensModal(),
    },
    {
      id: "act_challenge_decision",
      icon: "⚖",
      title: "Challenge This Decision (4-core / 16-full)",
      sub: "Clean-KV reviewer briefs + Sensor #5 Brick Health Lint & Sensor #6 Envelope Drift",
      keywords: "challenge decision reflection modes sensors lint drift clean-kv",
      run: () => configReflectionCtrl?.openChallengeModal(),
    },
    {
      id: "act_check_wrap_reflect",
      icon: "🧭",
      title: "Check 75% Wrap & Reflect Status",
      sub: "Query context fill checkpoint and 4-step deliberate rehydrate plan",
      keywords: "wrap reflect checkpoint context 75 rehydrate bricks",
      run: async () => {
        const res = await configReflectionCtrl?.refreshCheckpoint();
        if (res) {
          const pct = Math.round(Number(res.utilization_pct || 0) * 100);
          showBreadcrumb(`Context checkpoint: ${pct}% (${res.status || "ok"})`);
        }
      },
    },
    {
      id: "act_open_swarm",
      icon: "🔀",
      title: "Open Split Swarm Tab",
      sub: "Multi-view parallel KV comparison workbench",
      keywords: "swarm parallel split lanes compare",
      run: () => ensureCodeIdeTab("swarm"),
    },
    {
      id: "act_open_inspector",
      icon: "🔬",
      title: "Open KV Inspector Tab",
      sub: "3-tier VRAM hierarchy, KQL catalog & 64-tok page explorer",
      keywords: "inspector vram pages kql memory",
      run: () => ensureCodeIdeTab("kv_inspector"),
    },
    {
      id: "act_open_sigkv",
      icon: "🧬",
      title: "Open Live Decoding Agents (SIGKV)",
      sub: "Inspect active <think> streams, Sterile Cockpit locks & mid-decode hot-swaps",
      keywords: "sigkv hotswap neurosurgery decoding agents sterile cockpit think",
      run: async () => {
        await ensureCodeIdeTab("kv_inspector");
        setTimeout(() => sdk.ui.emitLocal("sigkv_focus", {}), 30);
      },
    },
    {
      id: "act_open_tutorials",
      icon: "🐧",
      title: "Open Interactive Penguin Studio Tutorials",
      sub: "5 live-inference walkthroughs (Mini-Tetris↔Mini-Snake, Store Policy, 8-Agent Swarm, SIGKV, Coding A/B)",
      keywords: "tutorial interactive penguin tetris snake guide walkthrough onboarding learn midbus hotswap coding ab",
      run: () => tutorialsCtrl?.openHub(),
    },
    {
      id: "act_open_tutorial_helper",
      icon: "🤖",
      title: "Ask Studio Helper Agent (Glow Widgets & Explain)",
      sub: "Built-in interactive UI helper — explains controls, lights up glowing beacons & runs demos in any browser",
      keywords: "helper agent ask glow highlight spotlight explain webmcp assistant",
      run: () => tutorialsCtrl?.openHelper(),
    },
    {
      id: "act_open_setup_wizard",
      icon: "⚙",
      title: "Open Hardware Quick-Setup Wizard",
      sub: "Probe local GPUs/ports, hot-swap Helios/llama.cpp/OpenAI adapter (≥64k floor)",
      keywords: "hardware setup wizard backend adapter helios llama ollama model",
      run: () => voiceWizardCtrl?.openSetupWizard(),
    },
    {
      id: "act_describe_view",
      icon: "🔊",
      title: "Describe Current View (Alt+D)",
      sub: "Blind-friendly canonical summary of theme, backend, mounted bricks & focus",
      keywords: "describe view narrator blind screen reader alt+d voice",
      run: () => voiceWizardCtrl?.describeCurrentView(),
    },
    {
      id: "act_toggle_sr_passthrough",
      icon: "♿",
      title: "Toggle Screen-Reader Pass-Through (Alt+Shift+S)",
      sub: "Mute browser TTS so Orca/NVDA/JAWS has exclusive speech priority",
      keywords: "screen reader passthrough orca nvda jaws mute tts voice",
      run: () => voiceWizardCtrl?.toggleSrPassThrough(),
    },
    {
      id: "act_voice_ptt",
      icon: "🎙",
      title: "Push-to-Talk Voice Draft (Alt+V)",
      sub: "Half-duplex voice draft into message composer (never auto-sends)",
      keywords: "voice mic microphone push to talk ptt dictate",
      run: () => voiceWizardCtrl?.startPTT(),
    },
    {
      id: "act_open_webmcp_guide",
      icon: "🌐",
      title: "Chrome WebMCP Flag Setup Guide",
      sub: "Enable chrome://flags/#enable-webmcp-testing & inspect Split-Authority MCP",
      keywords: "webmcp mcp chrome flag modelContext bridge kb",
      run: () => webmcpBridgeCtrl?.openWebMCPGuide(),
    },
    {
      id: "act_pin_kb_brick",
      icon: "📚",
      title: "Pin Companion KB Brick (canon:docs_md:v1)",
      sub: "1-click read-only Studio Companion KB pin (0 B SSD wear)",
      keywords: "kb companion docs brick pin kvb3 canon",
      run: () => webmcpBridgeCtrl?.pinCompanionKbBrick(),
    },
    {
      id: "act_open_arena",
      icon: "⚡",
      title: "Open KV-OS Arena & Flight Recorder",
      sub: "Live side-by-side Standard Chat vs KV-GraphRAG OS, W0 memory & timeline scrubber",
      keywords: "arena flight recorder scrubber w0 sprawl kvos demo",
      run: () => ensureCodeIdeTab("arena"),
    },
    {
      id: "act_open_a11y",
      icon: "♿",
      title: "Accessibility Settings",
      sub: "High contrast (AAA), colorblind tier shapes, font scale, target size & send shortcut",
      keywords: "a11y accessibility contrast dyslexic font size keyboard screen reader",
      run: () => openA11yDrawer(),
    },
  ]);

  // 2. Skins
  const skinCandidates = (st.skins || []).map((sk) => {
    const hasTag = String(sk.name || "").toLowerCase().includes("[sandbox]");
    const label = `${sk.name}${sk.trust_mode === "iframe" && !hasTag ? " [Sandbox]" : ""}`;
    return {
      id: `skin_${sk.id}`,
      icon: "🎨",
      title: label,
      sub: sk.description || `Skin · ${sk.id}`,
      keywords: `skin ui workbench ${sk.id} ${sk.trust_mode}`,
      badge: sk.id === st.skinId ? "Active" : (sk.trust_mode === "iframe" ? "Sandbox" : "Skin"),
      badgeCls: sk.id === st.skinId ? "badge-emerald" : "",
      run: async () => {
        await sdk.skins.switchTo(sk.id);
        await sdk.refreshState();
        showBreadcrumb(`Switched skin → ${label}`);
      },
    };
  });
  pushScored("Skins", skinCandidates);

  // 3. Themes
  pushScored(
    "Themes",
    PALETTE_THEMES.map((th) => ({
      id: `theme_${th.id}`,
      icon: "◐",
      title: th.title,
      sub: th.sub,
      keywords: `theme color dark light ${th.id}`,
      badge: currentTheme === th.id ? "Active" : "Theme",
      badgeCls: currentTheme === th.id ? "badge-emerald" : "",
      run: () => {
        if (applyThemeFn) applyThemeFn(th.id, { persist: true, broadcast: true });
        showBreadcrumb(`Theme → ${th.title}`);
      },
    }))
  );

  // 4. Lenses & Snapshots
  const lensAndSnapCandidates = [
    ...(st.lenses || []).map((l) => ({
      id: `lens_${l.id}`,
      icon: "🔭",
      title: `Lens: ${l.name}`,
      sub: `${(l.mounted_ids || []).length} T1 · ${l.hot_id ? "1 Hot T2" : "0 Hot"}`,
      keywords: `lens context activate ${l.id} ${l.name}`,
      badge: l.id === st.activeLens?.id ? "Active" : "Lens",
      badgeCls: l.id === st.activeLens?.id ? "badge-emerald" : "",
      run: async () => {
        await sdk.lenses.activate(l.id);
        await sdk.refreshState();
        showBreadcrumb(`Activated lens "${l.name}"`);
      },
    })),
    ...[...(st.snapshots || [])].reverse().map((s) => ({
      id: `snap_${s.id}`,
      icon: "📸",
      title: `Restore Snapshot: ${s.name}`,
      sub: `${(s.brick_ids || []).length} bricks · ${fmtTokens(s.total_tokens)} tok`,
      keywords: `snapshot restore context ${s.name} ${(s.brick_titles || []).join(" ")}`,
      badge: "Snapshot",
      badgeCls: "badge-T0",
      run: async () => {
        const res = await sdk.snapshots.restore(s.id);
        showBreadcrumb(`Restored snapshot "${s.name}"${notFound(res, "the set")}`, res.undo_event_id || null);
        await sdk.refreshState();
      },
    })),
  ];
  pushScored("Lenses & Snapshots", lensAndSnapCandidates);

  // 5. KQL Presets
  pushScored(
    "KQL Presets",
    PALETTE_KQL_PRESETS.map((kp) => ({
      id: kp.id,
      icon: "⌕",
      title: kp.title,
      sub: kp.kql,
      keywords: `kql query catalog sql ${kp.title} ${kp.kql}`,
      badge: "KQL",
      badgeCls: "badge-T1",
      run: () => runKqlPresetFromPalette(kp.title, kp.kql),
    }))
  );

  // 6. Workspace Files
  const fileCandidates = (cachedFiles || []).map((f) => {
    const b = mountedByPath.get(f.path);
    return {
      id: `file_${f.path}`,
      kind: "file",
      filePath: f.path,
      icon: b ? "●" : "📄",
      title: f.path,
      sub: `${fmtTokens(f.est_tokens)} tok · Shift+↵ mount T1`,
      keywords: `${f.name} ${f.path} file open mount`,
      badge: b ? b.tier : "Open",
      badgeCls: b ? `badge-${b.tier}` : "",
      run: async ({ shiftKey = false } = {}) => {
        if (shiftKey) {
          await sdk.kv.mountFile(f.path, "T1");
          showBreadcrumb(`Mounted ${f.path} (T1) onto GPU KV bus`);
          await sdk.refreshState();
        } else {
          sdk.ui.emitLocal("open_file", { path: f.path, switchToIde: true });
        }
      },
    };
  });
  pushScored("Workspace Files", fileCandidates, q ? 12 : 8);

  if (q.length >= 2 && !memPrefixMatch) {
    groups.push({
      category: "Hybrid GraphRAG Search (mem.search)",
      items: [
        {
          id: `mem_search_fallback_${q}`,
          icon: "🔍",
          title: `Hybrid mem.search for "${q}"`,
          sub: "Search symbols, content & 1-hop graph neighbors · Stage hits to RAM Headroom (0 Attn)",
          badge: "FTS5 + PPR",
          badgeCls: "badge-T1",
          run: () => {
            ensureCodeIdeTab("kv_inspector");
            setTimeout(() => sdk.ui.emitLocal("mem_search_open", { query: q }), 30);
          },
        },
      ],
    });
  }

  return groups;
}

function updateCommandPaletteHighlight() {
  const host = $("#cmd-palette-results");
  if (!host) return;
  host.querySelectorAll(".cmd-item").forEach((el) => {
    const idx = Number(el.dataset.cmdIdx);
    const isAct = idx === cmdPaletteActiveIdx;
    el.classList.toggle("active", isAct);
    el.setAttribute("aria-selected", isAct ? "true" : "false");
    if (isAct) el.scrollIntoView({ block: "nearest" });
  });
}

async function executePaletteItem(item, opts = {}) {
  if (!item) return;
  closeCommandPalette();
  try {
    await item.run(opts);
  } catch (err) {
    showBreadcrumb(`Command error: ${err.message}`);
  }
}

function renderCommandPalette() {
  const host = $("#cmd-palette-results");
  if (!host) return;
  const groups = buildCommandPaletteItems(cmdPaletteQuery);
  cmdPaletteItems = [];
  if (!groups.length) {
    host.innerHTML = `<div class="cmd-palette-empty">No matching actions, lenses, snapshots, or files for "${esc(cmdPaletteQuery)}".</div>`;
    return;
  }

  let flatIdx = 0;
  const html = [];
  for (const grp of groups) {
    html.push(`<div class="cmd-group-hdr">${esc(grp.category)}</div>`);
    for (const item of grp.items) {
      const idx = flatIdx++;
      cmdPaletteItems.push(item);
      const isAct = idx === Math.min(cmdPaletteActiveIdx, Math.max(0, cmdPaletteItems.length - 1));
      html.push(`
        <div class="cmd-item ${isAct ? "active" : ""}" role="option" aria-selected="${isAct ? "true" : "false"}" data-cmd-idx="${idx}">
          <div class="cmd-item-main">
            <span class="cmd-item-icon">${esc(item.icon || "▸")}</span>
            <div class="cmd-item-text">
              <span class="cmd-item-title">${esc(item.title)}</span>
              ${item.sub ? `<span class="cmd-item-sub">${esc(item.sub)}</span>` : ""}
            </div>
          </div>
          <div class="cmd-item-right">
            ${item.badge ? `<span class="badge ${esc(item.badgeCls || "")}">${esc(item.badge)}</span>` : ""}
            ${
              item.kind === "file"
                ? `<span class="btn btn-xs btn-accent cmd-mount-chip" data-cmd-mount="${idx}" aria-hidden="true" title="Click or press Shift+Enter to mount directly to GPU KV (T1)">+ T1</span>`
                : ""
            }
          </div>
        </div>
      `);
    }
  }
  if (cmdPaletteActiveIdx >= cmdPaletteItems.length) {
    cmdPaletteActiveIdx = Math.max(0, cmdPaletteItems.length - 1);
  }
  host.innerHTML = html.join("");
  updateCommandPaletteHighlight();

  host.querySelectorAll("[data-cmd-mount]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const idx = Number(btn.dataset.cmdMount);
      const item = cmdPaletteItems[idx];
      if (item) executePaletteItem(item, { shiftKey: true });
    });
  });

  host.querySelectorAll(".cmd-item").forEach((el) => {
    const idx = Number(el.dataset.cmdIdx);
    el.addEventListener("mouseenter", () => {
      cmdPaletteActiveIdx = idx;
      updateCommandPaletteHighlight();
    });
    el.addEventListener("click", (ev) => {
      const item = cmdPaletteItems[idx];
      if (item) executePaletteItem(item, { shiftKey: ev.shiftKey });
    });
  });
}

function trapModalFocus(container, ev) {
  if (!container) return () => {};
  // Support 1-argument installer signature: trapFocusInModal(overlay) -> cleanup()
  if (!ev) {
    const onKeyDown = (e) => trapModalFocus(container, e);
    container.addEventListener("keydown", onKeyDown);
    return () => container.removeEventListener("keydown", onKeyDown);
  }
  if (ev.key !== "Tab") return;
  const focusable = Array.from(
    container.querySelectorAll(
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
    )
  ).filter((el) => el.offsetParent !== null);
  if (!focusable.length) return;
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (ev.shiftKey && document.activeElement === first) {
    ev.preventDefault();
    last.focus();
  } else if (!ev.shiftKey && document.activeElement === last) {
    ev.preventDefault();
    first.focus();
  }
}

function syncModalInert() {
  const appRoot = $("#studio-app");
  if (!appRoot) return;
  const anyOpen = [
    "#cmd-palette-overlay",
    "#a11y-drawer-overlay",
    "#config-drawer-overlay",
    "#challenge-drawer-overlay",
    "#studio-prompt-overlay",
    "#setup-wizard-overlay",
    "#webmcp-guide-overlay",
    "#tutorial-hub-overlay",
    "#tutorial-complete-overlay",
    "#kvcore-wizard-overlay",
    "#spatial-lens-overlay",
  ].some((sel) => {
    const el = $(sel);
    return Boolean(el && !el.classList.contains("hidden"));
  });
  appRoot.inert = anyOpen;
}

let cmdPalettePrevFocus = null;

function openCommandPalette() {
  const overlay = $("#cmd-palette-overlay");
  const inp = $("#cmd-palette-input");
  if (!overlay || !inp) return;
  cmdPalettePrevFocus = document.activeElement;
  cmdPaletteOpen = true;
  cmdPaletteQuery = "";
  cmdPaletteActiveIdx = 0;
  overlay.classList.remove("hidden");
  syncModalInert();
  inp.value = "";
  renderCommandPalette();
  inp.focus();
}

function closeCommandPalette() {
  const overlay = $("#cmd-palette-overlay");
  if (!overlay) return;
  cmdPaletteOpen = false;
  overlay.classList.add("hidden");
  syncModalInert();
  if (cmdPalettePrevFocus && typeof cmdPalettePrevFocus.focus === "function" && document.contains(cmdPalettePrevFocus)) {
    cmdPalettePrevFocus.focus();
  }
  cmdPalettePrevFocus = null;
}

function toggleCommandPalette() {
  if (cmdPaletteOpen) closeCommandPalette();
  else openCommandPalette();
}

// ---------------------------------------------------------------------------
// WCAG 2.2 AA/AAA Live Announcer, Accessibility Settings Drawer & Prompt Modal
// ---------------------------------------------------------------------------

const DEFAULT_A11Y_PREFS = {
  patterns: false,
  scale: "100",
  font: "default",
  target: "standard",
  motion: "system",
  sendKey: "enter",
  verbosity: "concise",
};

function loadA11yPrefs() {
  try {
    const raw = JSON.parse(localStorage.getItem("kvlink-studio-a11y") || "{}");
    return { ...DEFAULT_A11Y_PREFS, ...(raw && typeof raw === "object" ? raw : {}) };
  } catch {
    return { ...DEFAULT_A11Y_PREFS };
  }
}

function announceLive(message, politeness = "polite") {
  const target = document.getElementById(politeness === "assertive" ? "studio-live-assertive" : "studio-live-polite");
  if (!target) return;
  target.textContent = "";
  requestAnimationFrame(() => {
    target.textContent = String(message || "");
  });
}

const VALID_A11Y_SCALES = new Set(["100", "115", "130", "150"]);
const VALID_A11Y_FONTS = new Set(["default", "atkinson", "opendyslexic"]);

function applyA11yPrefs(prefs, { persist = true, broadcast = true } = {}) {
  const raw = { ...DEFAULT_A11Y_PREFS, ...(prefs || {}) };
  const p = {
    ...raw,
    scale: VALID_A11Y_SCALES.has(String(raw.scale || "100")) ? String(raw.scale || "100") : "100",
    font: VALID_A11Y_FONTS.has(String(raw.font || "default")) ? String(raw.font || "default") : "default",
    target: raw.target === "large" ? "large" : "standard",
    motion: raw.motion === "reduce" ? "reduce" : "system",
    patterns: Boolean(raw.patterns),
  };
  const root = document.documentElement;
  if (p.patterns) root.dataset.a11yPatterns = "on";
  else delete root.dataset.a11yPatterns;
  if (p.scale !== "100") root.dataset.a11yScale = p.scale;
  else delete root.dataset.a11yScale;
  if (p.font !== "default") root.dataset.a11yFont = p.font;
  else delete root.dataset.a11yFont;
  if (p.target === "large") root.dataset.a11yTarget = "large";
  else delete root.dataset.a11yTarget;
  if (p.motion === "reduce") root.dataset.a11yMotion = "reduce";
  else delete root.dataset.a11yMotion;

  const chkPat = $("#a11y-patterns-chk");
  if (chkPat) chkPat.checked = Boolean(p.patterns);
  const selScale = $("#a11y-scale-select");
  if (selScale) selScale.value = String(p.scale || "100");
  const selFont = $("#a11y-font-select");
  if (selFont) selFont.value = String(p.font || "default");
  const selTarget = $("#a11y-target-select");
  if (selTarget) selTarget.value = String(p.target || "standard");
  const selMotion = $("#a11y-motion-select");
  if (selMotion) selMotion.value = String(p.motion || "system");
  const selSend = $("#a11y-sendkey-select");
  if (selSend) selSend.value = String(p.sendKey || "enter");
  const selVerb = $("#a11y-verbosity-select");
  if (selVerb) selVerb.value = String(p.verbosity || "concise");

  if (persist) {
    try {
      localStorage.setItem("kvlink-studio-a11y", JSON.stringify(p));
    } catch {
      // Ignore storage errors
    }
  }
  if (broadcast) {
    sdk.ui.emitLocal("a11y_changed", { prefs: p });
  }
  return p;
}

let a11yDrawerPrevFocus = null;

function openA11yDrawer() {
  const ov = $("#a11y-drawer-overlay");
  if (!ov) return;
  a11yDrawerPrevFocus = document.activeElement;
  ov.classList.remove("hidden");
  syncModalInert();
  applyA11yPrefs(loadA11yPrefs(), { persist: false, broadcast: false });
  const th = $("#a11y-theme-preset");
  if (th) th.value = document.documentElement.dataset.theme || "sage-light";
  (th || $("#btn-close-a11y"))?.focus();
  window.dispatchEvent(new CustomEvent("kvlink:a11y-opened", {}));
}

function closeA11yDrawer() {
  const ov = $("#a11y-drawer-overlay");
  if (!ov || ov.classList.contains("hidden")) return;
  ov.classList.add("hidden");
  syncModalInert();
  if (a11yDrawerPrevFocus && typeof a11yDrawerPrevFocus.focus === "function" && document.contains(a11yDrawerPrevFocus)) {
    a11yDrawerPrevFocus.focus();
  }
  a11yDrawerPrevFocus = null;
  window.dispatchEvent(new CustomEvent("kvlink:a11y-closed", {}));
}

function wireA11yDrawer(applyStudioTheme) {
  applyA11yPrefs(loadA11yPrefs(), { persist: false, broadcast: false });
  $("#btn-a11y-drawer")?.addEventListener("click", () => openA11yDrawer());
  $("#btn-close-a11y")?.addEventListener("click", () => closeA11yDrawer());
  $("#btn-a11y-done")?.addEventListener("click", () => closeA11yDrawer());
  $("#a11y-drawer-overlay")?.addEventListener("click", (ev) => {
    if (ev.target === $("#a11y-drawer-overlay")) closeA11yDrawer();
  });
  $("#a11y-drawer-overlay")?.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      closeA11yDrawer();
    }
  });
  $("#a11y-theme-preset")?.addEventListener("change", (ev) => {
    applyStudioTheme(ev.target.value, { persist: true, broadcast: true });
  });
  const bindPref = (sel, key, transform = (v) => v) => {
    $(sel)?.addEventListener("change", (ev) => {
      const next = { ...loadA11yPrefs(), [key]: transform(ev.target.type === "checkbox" ? ev.target.checked : ev.target.value) };
      applyA11yPrefs(next, { persist: true, broadcast: true });
      announceLive(`Accessibility setting ${key} updated.`);
    });
  };
  bindPref("#a11y-patterns-chk", "patterns", Boolean);
  bindPref("#a11y-scale-select", "scale");
  bindPref("#a11y-font-select", "font");
  bindPref("#a11y-target-select", "target");
  bindPref("#a11y-motion-select", "motion");
  bindPref("#a11y-sendkey-select", "sendKey");
  bindPref("#a11y-verbosity-select", "verbosity");
  $("#btn-a11y-reset")?.addEventListener("click", () => {
    applyA11yPrefs(DEFAULT_A11Y_PREFS, { persist: true, broadcast: true });
    applyStudioTheme("sage-light", { persist: true, broadcast: true });
    announceLive("Accessibility settings reset to defaults.");
  });
  $("#btn-a11y-table-view")?.addEventListener("click", async () => {
    closeA11yDrawer();
    if (loadedSkinId === "graph_explorer") {
      sdk.ui.openTab("matrix");
      announceLive("Switched Graph Explorer to accessible Matrix table view.");
    } else {
      await ensureCodeIdeTab("kv_inspector");
      announceLive("Opened KV Inspector accessible table view.");
    }
  });
}

let activePromptCleanup = null;

function openPromptDialog({ title = "Input", label = "Value", placeholder = "", defaultValue = "", confirmLabel = "Confirm" } = {}) {
  const ov = $("#studio-prompt-overlay");
  const form = $("#studio-prompt-form");
  const inp = $("#studio-prompt-input");
  if (!ov || !form || !inp) return Promise.resolve(null);
  if (typeof activePromptCleanup === "function") {
    activePromptCleanup(null);
  }
  const prevFocus = document.activeElement;
  $("#studio-prompt-title").textContent = title;
  $("#studio-prompt-label").textContent = label;
  $("#studio-prompt-submit").textContent = confirmLabel;
  inp.placeholder = placeholder;
  inp.value = defaultValue;
  ov.classList.remove("hidden");
  syncModalInert();
  inp.focus();
  inp.select();

  return new Promise((resolve) => {
    const cleanup = (val) => {
      if (activePromptCleanup === cleanup) activePromptCleanup = null;
      ov.classList.add("hidden");
      syncModalInert();
      form.removeEventListener("submit", onSubmit);
      $("#studio-prompt-cancel")?.removeEventListener("click", onCancel);
      ov.removeEventListener("click", onBackdrop);
      ov.removeEventListener("keydown", onKey);
      if (prevFocus && typeof prevFocus.focus === "function" && document.contains(prevFocus)) prevFocus.focus();
      resolve(val);
    };
    activePromptCleanup = cleanup;
    const onSubmit = (ev) => {
      ev.preventDefault();
      cleanup(inp.value);
    };
    const onCancel = () => cleanup(null);
    const onBackdrop = (ev) => {
      if (ev.target === ov) cleanup(null);
    };
    const onKey = (ev) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        cleanup(null);
      }
    };
    form.addEventListener("submit", onSubmit);
    $("#studio-prompt-cancel")?.addEventListener("click", onCancel);
    ov.addEventListener("click", onBackdrop);
    ov.addEventListener("keydown", onKey);
  });
}
window.KVLinkStudioPrompt = openPromptDialog;

// Expose real Studio automation & director handle for live mid-bus edit/evict recordings
window.KVLinkStudioDirector = {
  openLeftTab(tabName) {
    const btn = document.querySelector(`.rail-tab[data-rail="${tabName}"]`);
    if (btn) btn.click();
    return Boolean(btn);
  },
  openFile(relPath) {
    activeFilePath = relPath;
    sdk.ui.emitLocal("open_file", { path: relPath });
    return true;
  },
  async mountFile(relPath, tier = "T1") {
    const res = await sdk.kv.mountFile(relPath, tier);
    await sdk.refreshState();
    return res;
  },
  async evictBrick(brickIdOrPath) {
    const res = await sdk.kv.evict(brickIdOrPath);
    await sdk.refreshState();
    return res;
  },
  async syncKv() {
    const res = await sdk.kv.sync();
    await sdk.refreshState();
    return res;
  },
  getState() {
    return sdk.getState();
  },
  openConfigDrawer(group = null) {
    configReflectionCtrl?.openConfigDrawer(group);
    return Boolean(configReflectionCtrl);
  },
  openChallengeModal(opts = {}) {
    configReflectionCtrl?.openChallengeModal(opts);
    return Boolean(configReflectionCtrl);
  },
  openChimeraVoice() {
    chimeraVoiceCtrl?.openDrawer();
    return Boolean(chimeraVoiceCtrl);
  },
  openKvCoreWizard() {
    chimeraChatUxCtrl?.openKvCoreWizard();
    return Boolean(chimeraChatUxCtrl);
  },
  openSpatialLens() {
    chimeraChatUxCtrl?.openSpatialLensModal();
    return Boolean(chimeraChatUxCtrl);
  },
  setBrainTelemetryOpen(open) {
    chimeraChatUxCtrl?.setBrainTelemetryOpen(Boolean(open));
    return Boolean(chimeraChatUxCtrl);
  },
  refreshCheckpoint(opts = {}) {
    return configReflectionCtrl?.refreshCheckpoint(opts);
  },
};

async function boot() {
  wireEvents();
  if ($("#guard-switches")) renderSwitches($("#guard-switches"), sdk.switches, (text) => showBreadcrumb(text));
  configReflectionCtrl = initConfigAndReflectionUI({
    sdk,
    announceLive,
    showBreadcrumb,
    syncOverlayInert: syncModalInert,
    getState: () => sdk.getState(),
    refreshShell: () => sdk.refreshState(),
  });
  voiceWizardCtrl = initVoiceAndWizard({
    sdk,
    announceLive,
    showBreadcrumb,
    syncOverlayInert: syncModalInert,
    trapFocusInModal: trapModalFocus,
    getState: () => sdk.getState(),
    refreshShell: () => sdk.refreshState(),
  });
  chimeraVoiceCtrl = initChimeraVoiceUI({
    sdk,
    announceLive,
    showBreadcrumb,
    syncOverlayInert: syncModalInert,
    trapFocusInModal: trapModalFocus,
  });
  chimeraChatUxCtrl = initChimeraChatUX({
    sdk,
    announceLive,
    showBreadcrumb,
    syncOverlayInert: syncModalInert,
    trapFocusInModal: trapModalFocus,
    openConfigDrawer: (group) => configReflectionCtrl?.openConfigDrawer(group),
    refreshShell: () => sdk.refreshState(),
  });
  webmcpBridgeCtrl = initWebMCPAndCompanionKB({
    sdk,
    announceLive,
    showBreadcrumb,
    syncOverlayInert: syncModalInert,
    trapFocusInModal: trapModalFocus,
    getState: () => sdk.getState(),
    voiceWizardCtrl,
  });
  tutorialsCtrl = initTutorials({
    sdk,
    announceLive,
    showBreadcrumb,
    syncOverlayInert: syncModalInert,
    trapFocusInModal: trapModalFocus,
    ensureCodeIdeTab,
    openA11yDrawer,
    voiceWizardCtrl,
    sendChatPrompt: (text) => sendChatMessage(text),
    openPerfPopover: () => {
      if (!perfPopoverOpen) $("#perf-meter-btn")?.click();
    },
    openLoopPopover: () => {
      const pop = $("#loop-osc-popover");
      if (pop && pop.classList.contains("hidden")) $("#loop-pill")?.click();
    },
  });
  sdk.subscribe(renderShell);
  sdk.connectEvents();
  await sdk.refreshState();
  await loadFilesList();
  refreshSigkvPill().catch(() => {});
}

boot().catch((err) => console.error("[KVDeck Studio] boot error:", err));

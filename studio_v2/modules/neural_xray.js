/**
 * KVDeck Studio v2 — Optional Neural Link X-Ray Strip (Developer Mode Only)
 *
 * Pure ES module rendering continuous PlatoEar audio vector projections onto the
 * active LLM's native token embedding manifold (`[PROS/JELAR]` orthogonal slots +
 * top-2 nearest vocab tokens + cosine similarities).
 *
 * Strict calm-surface invariant:
 *   OFF by default (`devMode && neuralLinkXray` MUST both be true to render or request).
 */
import { escapeHtml } from "./utils.js";

export function shouldShowNeuralXray(state) {
  return Boolean(state && state.devMode && state.neuralLinkXray);
}

export function normalizeSlotType(raw) {
  const s = String(raw || "speech").trim().toLowerCase();
  if (s === "prosody" || s === "jelar" || s === "prosody_jelar") return "prosody";
  if (s === "pause" || s === "silence") return "pause";
  if (s === "boundary" || s === "start" || s === "end") return "boundary";
  return "speech";
}

function cleanTokenLabel(raw) {
  const s = String(raw ?? "");
  if (!s) return "∅";
  return s.replace(/\n/g, "↵").replace(/\t/g, "⇥").trim() || "␣";
}

export function formatXrayTokenChip(tok, fallbackIdx = 0) {
  const idx = Number.isFinite(Number(tok?.idx)) ? Number(tok.idx) : fallbackIdx;
  const slotType = normalizeSlotType(tok?.slot_type);
  const label = String(tok?.label || "").trim();
  const neighbors = Array.isArray(tok?.top_neighbors) ? tok.top_neighbors.slice(0, 2) : [];
  const top1 = neighbors[0] || null;
  const top2 = neighbors[1] || null;
  const cosRaw =
    top1 && Number.isFinite(Number(top1.cosine))
      ? Number(top1.cosine)
      : Number.isFinite(Number(tok?.cosine))
        ? Number(tok.cosine)
        : null;

  let displayText = label;
  if (slotType === "prosody") {
    displayText = label ? `[${label}]` : "[PROS/JELAR]";
  } else if (slotType === "boundary") {
    displayText = label || (idx === 0 ? "<start>" : "<end>");
  } else if (top1) {
    const t1 = cleanTokenLabel(top1.token);
    const t2 = top2 ? cleanTokenLabel(top2.token) : "";
    displayText = t2 && t2 !== t1 ? `${t1}/${t2}` : t1;
  } else if (slotType === "pause") {
    displayText = "·";
  } else if (!displayText) {
    displayText = `tok_${idx}`;
  }

  let cosineBand = "low";
  if (cosRaw !== null) {
    if (cosRaw >= 0.7) cosineBand = "high";
    else if (cosRaw >= 0.35) cosineBand = "mid";
  }

  const tipParts = [`#${idx}`, `slot=${slotType}`];
  if (label) tipParts.push(label);
  if (neighbors.length) {
    const nDesc = neighbors
      .map((n, i) => {
        const c = Number.isFinite(Number(n.cosine)) ? Number(n.cosine).toFixed(2) : "—";
        const tid = n.token_id !== undefined && n.token_id !== null ? ` (id:${n.token_id})` : "";
        return `#${i + 1} ${cleanTokenLabel(n.token)} ${c}${tid}`;
      })
      .join(" | ");
    tipParts.push(nDesc);
  }
  if (Number.isFinite(Number(tok?.rms))) {
    tipParts.push(`rms=${Number(tok.rms).toFixed(4)}`);
  }

  return {
    idx,
    slotType,
    displayText,
    cosine: cosRaw,
    cosineText: cosRaw !== null ? cosRaw.toFixed(2) : "—",
    cosineBand,
    neighbors,
    tooltip: tipParts.join(" · "),
  };
}

export function renderNeuralXrayStripHtml(xrayPayload, { compact = false } = {}) {
  const tokens = Array.isArray(xrayPayload?.xray_tokens) ? xrayPayload.xray_tokens : [];
  const meta = xrayPayload?.xray_meta && typeof xrayPayload.xray_meta === "object" ? xrayPayload.xray_meta : {};
  const manifold = String(meta.manifold || (xrayPayload?.hidden_size === 6656 ? "Muse-Glimmer" : "LLM Manifold"));
  const turnLabel = xrayPayload?.turn_id ? `Turn #${xrayPayload.turn_id}` : "Standby";
  const hzLabel = Number.isFinite(Number(xrayPayload?.effective_hz))
    ? `${Number(xrayPayload.effective_hz).toFixed(1)} Hz`
    : null;
  const msLabel = Number.isFinite(Number(meta.compute_ms)) ? `${Number(meta.compute_ms).toFixed(1)} ms` : null;
  const metaBits = [manifold, turnLabel, tokens.length ? `${tokens.length} tok` : null, hzLabel, msLabel].filter(Boolean);

  if (!tokens.length) {
    return `
      <div class="xray-strip-card${compact ? " is-compact" : ""}">
        <div class="xray-head">
          <span class="xray-title">Neural Link X-Ray</span>
          <span class="xray-meta mono">${escapeHtml(metaBits.join(" · "))}</span>
        </div>
        <div class="xray-empty">Speak a turn to inspect PlatoEar → LLM manifold token projections.</div>
      </div>
    `;
  }

  const chipsHtml = tokens
    .map((tok, i) => {
      const c = formatXrayTokenChip(tok, i);
      const showCos = c.cosine !== null && c.slotType !== "boundary";
      return `
        <span class="xray-chip xray-slot-${escapeHtml(c.slotType)} xray-band-${escapeHtml(c.cosineBand)}" title="${escapeHtml(c.tooltip)}" data-xray-idx="${c.idx}" data-xray-slot="${escapeHtml(c.slotType)}">
          <span class="xray-idx mono">${c.idx}</span>
          <span class="xray-tok">${escapeHtml(c.displayText)}</span>
          ${showCos ? `<span class="xray-cos mono">${escapeHtml(c.cosineText)}</span>` : ""}
        </span>
      `;
    })
    .join("");

  const vocabNote =
    meta.vocab_loaded === false
      ? `<div class="xray-note mono">Slot layout active · cache vocab embedding table on Ear sidecar for word-neighbor cosines.</div>`
      : "";

  return `
    <div class="xray-strip-card${compact ? " is-compact" : ""}">
      <div class="xray-head">
        <span class="xray-title">Neural Link X-Ray</span>
        <span class="xray-meta mono">${escapeHtml(metaBits.join(" · "))}</span>
      </div>
      <div class="xray-chip-strip" role="list" aria-label="PlatoEar projected tokens">${chipsHtml}</div>
      ${vocabNote}
    </div>
  `;
}

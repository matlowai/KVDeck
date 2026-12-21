/** Existing goal ancestry and triage views, kept behind progressive disclosure. */
import { escapeHtml } from "./utils.js";
import { text as cleanEsc } from "./cockpit_console.js";

const shortSha = s => s ? "sha256:" + String(s).slice(0,12) : "";
function statusPillClass(status) {
  const st = String(status || "").toLowerCase();
  if (["passed", "accept"].includes(st)) return "pill-emerald";
  if (["degraded", "failed", "reject"].includes(st)) return "pill-red";
  if (["empty", "defer", "paused"].includes(st)) return "pill-amber";
  return "pill-sky";
}
export function renderArcsHtml(arcs) {
  if (!arcs.length) return `<div class="muted-xs">No active Goal Ancestry arcs in this snapshot yet.</div>`;
  return `<div class="mc-arcs-grid">${arcs
    .map((arc) => {
      const pct = Math.max(0, Math.min(100, Number(arc.progress_pct || 0)));
      const chain = Array.isArray(arc.goal_ancestry) && arc.goal_ancestry.length
        ? arc.goal_ancestry.map((g) => cleanEsc(g)).join(" › ")
        : "Workspace Goal";
      const counts = arc.total_nodes ? `${arc.done_nodes || 0}/${arc.total_nodes}` : `${pct.toFixed(0)}%`;
      return `<div class="mc-arc-row">
        <div class="mc-arc-head">
          <div class="mc-arc-titles">
            <span class="mc-arc-ancestry mono">${chain}</span>
            <strong class="mc-arc-title">${cleanEsc(arc.title || arc.id)}</strong>
          </div>
          <div class="mc-arc-meta">
            <span class="pill ${statusPillClass(arc.status)}">${escapeHtml(arc.status || "active")}</span>
            <span class="pill pill-mono">${escapeHtml(counts)} · ${pct.toFixed(0)}%</span>
          </div>
        </div>
        <div class="mc-progress-track" role="progressbar" aria-label="${cleanEsc(arc.title || arc.id)}" aria-valuenow="${pct.toFixed(0)}" aria-valuemin="0" aria-valuemax="100">
          <div class="mc-progress-fill" style="width:${pct.toFixed(1)}%"></div>
        </div>
      </div>`;
    })
    .join("")}</div>`;
}
export function renderTriageAndDonePanel(triageBoard, recentDone, formatTriageBucketMeta) {
  const axes = Array.isArray(triageBoard?.axes) ? triageBoard.axes : [];
  const buckets = triageBoard?.buckets || { A: [], B: [], C: [], D: [] };
  const colsHtml = ["A", "B", "C", "D"]
    .map((b) => {
      const meta = formatTriageBucketMeta(b);
      const items = Array.isArray(buckets[b]) ? buckets[b] : [];
      const cards = items.length
        ? items
            .map((it) => {
              const scores = it.scores || {};
              const pills = axes
                .filter((ax) => scores[ax] !== undefined && Number(scores[ax]) > 0)
                .map((ax) => `<span class="mc-axis-chip mono" title="${escapeHtml(ax)}: ${Number(scores[ax]).toFixed(1)}/10">${escapeHtml(ax.slice(0, 3))}:${Number(scores[ax]).toFixed(0)}</span>`)
                .join("");
              return `<div class="mc-triage-item">
                <div class="mc-triage-item-head"><strong>${cleanEsc(it.title || it.id)}</strong><span class="pill pill-mono">${Number(it.score_10 || 0).toFixed(1)}</span></div>
                ${pills ? `<div class="mc-axes-row">${pills}</div>` : ""}
                ${it.rationale ? `<div class="muted-xs">${cleanEsc(it.rationale)}</div>` : ""}
              </div>`;
            })
            .join("")
        : `<div class="muted-xs">Empty</div>`;
      return `<div class="subcard mc-bucket-col"><div class="subcard-title"><span>${escapeHtml(meta.label)}</span><span class="pill ${meta.pill}">${items.length}</span></div><div class="mc-bucket-list">${cards}</div></div>`;
    })
    .join("");
  const doneRows = recentDone.length
    ? recentDone
        .map((d) => {
          const sha = shortSha(d.evidence_sha256);
          const meta = `${d.id}${d.finished_utc ? ` · ${d.finished_utc}` : ""}${d.evidence_path ? ` · ${d.evidence_path}` : ""}`;
          return `<div class="mc-done-row">
            <div><div class="mc-item-title">${cleanEsc(d.title || d.id)}</div><div class="muted-xs mono">${escapeHtml(meta)}</div>${d.summary ? `<div class="muted-xs">${cleanEsc(d.summary)}</div>` : ""}</div>
            <div class="popover-row"><span class="pill ${statusPillClass(d.outcome)}">${escapeHtml(d.outcome || "Unreported")}</span>${sha ? `<span class="pill pill-mono" title="${escapeHtml(d.evidence_sha256)}">${escapeHtml(sha)}</span>` : ""}</div>
          </div>`;
        })
        .join("")
    : `<div class="muted-xs">No completed receipts yet.</div>`;
  return `<article class="card mc-panel">
    <div class="card-head">
      <div><h2 class="card-title">7-Axis 1–10 Triage Board (Buckets A / B / C / D)</h2><p class="card-sub mono">Axes: ${escapeHtml(axes.join(" · ") || "impact · evidence · novelty · feasibility · alignment · leverage · urgency")}</p></div>
    </div>
    <div class="mc-triage-grid">${colsHtml}</div>
    <details class="mc-done-details">
      <summary class="mc-done-summary"><span>Recently Finished &amp; Evidence Receipts</span><span class="pill pill-mono">${recentDone.length} items</span></summary>
      <div class="item-list" style="margin-top:10px;">${doneRows}</div>
    </details>
  </article>`;
}

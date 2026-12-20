/**
 * KVDeck Studio v2 — Mission Control Tab (`kvdeck.mission_control.v1` Plugin Seam)
 *
 * Top Bar: Active Provider Plugin badge + switcher + Refresh + Copy / Mount L0 (.kvb).
 * 4 Panels: (a) Sticky Goal Ancestry Arc Progress Bars, (b) Waiting for Dylan HITL Inbox,
 * (c) Ready Frontier (Slot-Broker schedulable), (d) 7-Axis 1-10 Triage Board (A/B/C/D)
 * + expandable Recently Finished with SHA-256 evidence badges.
 */
import { api } from "./api_client.js";
import { escapeHtml, showToast } from "./utils.js";

const TRIAGE_META = {
  A: { label: "Bucket A · Ship Now", pill: "pill-emerald" },
  B: { label: "Bucket B · Queue Next", pill: "pill-sky" },
  C: { label: "Bucket C · Hold / Probe", pill: "pill-amber" },
  D: { label: "Bucket D · Kill / Defer", pill: "pill-red" },
};

/** Defensive client-side `<think>` stripper (zero raw thinking traces in UI). */
export function stripThinkTracesClient(raw = "") {
  const s = String(raw ?? "");
  if (!s) return "";
  return s
    .replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, "")
    .replace(/<think\b[^>]*>[\s\S]*$/gi, "")
    .replace(/<\/think>/gi, "")
    .trim();
}

/** Pure helper: return display label & pill class for triage bucket A/B/C/D. */
export function formatTriageBucketMeta(bucket = "B") {
  return TRIAGE_META[String(bucket || "B").trim().toUpperCase()] || TRIAGE_META.B;
}

/** Pure helper: compute compact Mission Control summary counts from snapshot. */
export function summarizeMissionControlState(snapshot = null) {
  if (!snapshot || typeof snapshot !== "object") {
    return {
      providerName: "Unconfigured",
      providerId: "none",
      providerStatus: "empty",
      pendingInbox: 0,
      activeArcs: 0,
      readyCount: 0,
      doneCount: 0,
      triageCounts: { A: 0, B: 0, C: 0, D: 0 },
    };
  }
  const prov = snapshot.provider || {};
  const waiting = Array.isArray(snapshot.waiting_human) ? snapshot.waiting_human : [];
  const arcs = Array.isArray(snapshot.arcs) ? snapshot.arcs : [];
  const ready = Array.isArray(snapshot.ready_frontier) ? snapshot.ready_frontier : [];
  const done = Array.isArray(snapshot.recent_done) ? snapshot.recent_done : [];
  const buckets = snapshot.triage_board?.buckets || {};
  return {
    providerName: stripThinkTracesClient(prov.name || prov.id || "Plugin"),
    providerId: String(prov.id || "unknown"),
    providerStatus: String(prov.status || "live").toLowerCase(),
    pendingInbox: waiting.filter((w) => !w.resolved).length,
    activeArcs: arcs.filter((a) => !["done", "completed", "archived"].includes(String(a.status || "").toLowerCase())).length,
    readyCount: ready.length,
    doneCount: done.length,
    triageCounts: {
      A: Array.isArray(buckets.A) ? buckets.A.length : 0,
      B: Array.isArray(buckets.B) ? buckets.B.length : 0,
      C: Array.isArray(buckets.C) ? buckets.C.length : 0,
      D: Array.isArray(buckets.D) ? buckets.D.length : 0,
    },
  };
}

const shortSha = (sha) => (String(sha || "").trim() ? `sha256:${String(sha).trim().slice(0, 12)}` : "");
const cleanEsc = (val) => escapeHtml(stripThinkTracesClient(val));

function statusPillClass(status) {
  const st = String(status || "").toLowerCase();
  if (["live", "passed", "done", "accept"].includes(st)) return "pill-emerald";
  if (["degraded", "failed", "reject"].includes(st)) return "pill-red";
  if (["empty", "defer", "paused"].includes(st)) return "pill-amber";
  return "pill-sky";
}

function renderArcsHtml(arcs) {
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
        <div class="mc-progress-track" role="progressbar" aria-valuenow="${pct.toFixed(0)}" aria-valuemin="0" aria-valuemax="100">
          <div class="mc-progress-fill" style="width:${pct.toFixed(1)}%"></div>
        </div>
      </div>`;
    })
    .join("")}</div>`;
}

function renderInboxPanel(waiting, etmConfigured) {
  const pending = waiting.filter((w) => !w.resolved);
  const resolved = waiting.filter((w) => w.resolved);
  const etmBadge = etmConfigured
    ? `<span class="pill pill-emerald" title="Resolutions write 0600 cutoff_t0 preference seeds for epistemic-time-machine">ETM 0600 Seed ON</span>`
    : `<span class="pill pill-mono">ETM Seed Optional</span>`;

  const pendingHtml = pending.length
    ? pending
        .map((it) => {
          const did = String(it.decision_id || it.id || it.node_id || "");
          const sha = shortSha(it.evidence_sha256);
          const rec = it.recommended_choice ? `<span class="pill pill-sky">rec: ${escapeHtml(it.recommended_choice)}</span>` : "";
          const meta = `${did}${it.arc_id ? ` · ${it.arc_id}` : ""}${it.cutoff_t0 ? ` · t0 ${it.cutoff_t0}` : ""}`;
          return `<div class="mc-inbox-item" data-mc-item="${escapeHtml(did)}">
            <div class="mc-item-head">
              <div><div class="mc-item-title">${cleanEsc(it.title || did)}</div><div class="muted-xs mono">${escapeHtml(meta)}</div></div>
              <div class="popover-row">${rec}${sha ? `<span class="pill pill-mono" title="${escapeHtml(it.evidence_sha256)}">${escapeHtml(sha)}</span>` : ""}</div>
            </div>
            ${it.prompt ? `<div class="mc-item-body">${cleanEsc(it.prompt)}</div>` : ""}
            <div class="mc-inbox-controls">
              <input type="text" class="input input-sm mc-rationale-input" data-mc-rationale-for="${escapeHtml(did)}" maxlength="512" placeholder="1-line rationale (saved + stamped into 0600 ETM seed)…" aria-label="Rationale for ${escapeHtml(did)}" />
              <div class="mc-inbox-btns">
                <button type="button" class="btn btn-primary btn-xs" data-mc-resolve-id="${escapeHtml(did)}" data-mc-choice="accept">Accept</button>
                <button type="button" class="btn btn-danger-ghost btn-xs" data-mc-resolve-id="${escapeHtml(did)}" data-mc-choice="reject">Reject</button>
                <button type="button" class="btn btn-secondary btn-xs" data-mc-resolve-id="${escapeHtml(did)}" data-mc-choice="defer">Defer</button>
              </div>
            </div>
          </div>`;
        })
        .join("")
    : `<div class="muted-xs">Waiting for Dylan inbox is clear.</div>`;

  const resolvedHtml = resolved.length
    ? `<details class="mc-resolved-details"><summary class="muted-xs mono">Resolved (${resolved.length})</summary><div class="item-list" style="margin-top:8px;">${resolved
        .map((it) => {
          const r = it.resolution || {};
          const ch = String(r.choice || "resolved");
          return `<div class="mc-resolved-row">
            <div><span class="mono">${escapeHtml(it.decision_id || it.id)}</span> · ${cleanEsc(it.title || "")}</div>
            <div class="popover-row"><span class="pill ${statusPillClass(ch)}">${escapeHtml(ch)}</span>${r.rationale ? `<span class="muted-xs">${cleanEsc(r.rationale)}</span>` : ""}</div>
          </div>`;
        })
        .join("")}</div></details>`
    : "";

  return `<article class="card mc-panel">
    <div class="card-head">
      <div>
        <h2 class="card-title">Waiting for Dylan · HITL Inbox</h2>
        <p class="card-sub">1-click Accept / Reject / Defer + 1-line rationale &amp; <code>cutoff_t0</code> ETM seed.</p>
      </div>
      <div class="popover-row"><span class="pill ${pending.length ? "pill-amber" : "pill-emerald"}">${pending.length} pending</span>${etmBadge}</div>
    </div>
    <div class="item-list">${pendingHtml}</div>${resolvedHtml}
  </article>`;
}

function renderReadyPanel(ready) {
  const rows = ready.length
    ? ready
        .map((it) => {
          const bMeta = formatTriageBucketMeta(it.triage_bucket || "A");
          const deps = Array.isArray(it.depends_on) && it.depends_on.length ? `deps: ${it.depends_on.join(", ")}` : "0 blockers";
          const score = Number(it.score_10 || 0) > 0 ? `<span class="pill pill-mono">${Number(it.score_10).toFixed(1)}/10</span>` : "";
          return `<div class="mc-ready-row">
            <div class="mc-item-head">
              <div><div class="mc-item-title">${cleanEsc(it.title || it.id)}</div><div class="muted-xs mono">${escapeHtml(it.id)}${it.arc_id ? ` · ${escapeHtml(it.arc_id)}` : ""} · ${escapeHtml(deps)}</div></div>
              <div class="popover-row">
                <span class="pill pill-mono">${escapeHtml(it.slot_class || "cpu-only")}</span>
                <span class="pill ${bMeta.pill}">${escapeHtml(it.priority || "P1")} · ${escapeHtml(it.triage_bucket || "A")}</span>
                ${score}
              </div>
            </div>
            ${it.summary ? `<div class="muted-xs">${cleanEsc(it.summary)}</div>` : ""}
          </div>`;
        })
        .join("")
    : `<div class="muted-xs">No Slot-Broker schedulable frontier tasks queued.</div>`;

  return `<article class="card mc-panel">
    <div class="card-head">
      <div><h2 class="card-title">Ready Frontier (Slot-Broker Schedulable)</h2><p class="card-sub">Unblocked work items tagged by compute slot class &amp; priority.</p></div>
      <span class="pill pill-sky">${ready.length} ready</span>
    </div>
    <div class="item-list">${rows}</div>
  </article>`;
}

function renderTriageAndDonePanel(triageBoard, recentDone) {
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
            <div class="popover-row"><span class="pill ${statusPillClass(d.outcome)}">${escapeHtml(d.outcome || "passed")}</span>${sha ? `<span class="pill pill-mono" title="${escapeHtml(d.evidence_sha256)}">${escapeHtml(sha)}</span>` : ""}</div>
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

export function createMissionControlController({ state, onRefreshLight = null } = {}) {
  const $ = (id) => document.getElementById(id);
  let activeProviderId = null;
  let lastL0Brick = null;
  let showL0Preview = false;
  let loading = false;

  function updateSidebarBadge(snapshot) {
    const badge = $("mission-control-inbox-badge");
    if (!badge) return;
    const summary = summarizeMissionControlState(snapshot);
    badge.textContent = String(summary.pendingInbox);
    badge.classList.toggle("is-hidden", summary.pendingInbox <= 0);
  }

  async function refresh(providerId = activeProviderId) {
    loading = true;
    try {
      const snap = await api.getMissionControlSnapshot(providerId);
      state.missionControl = snap;
      activeProviderId = snap?.plugins?.active_id || snap?.provider?.id || providerId || null;
      updateSidebarBadge(snap);
      render();
      return snap;
    } catch (err) {
      const host = $("mission-control-root");
      if (host) host.innerHTML = `<article class="card"><div class="muted-xs">Mission Control unavailable: ${escapeHtml(err.message)}</div></article>`;
      return null;
    } finally {
      loading = false;
    }
  }

  async function handleCopyOrMountL0(mountNow = false) {
    try {
      const brick = await api.getMissionControlL0Brick(activeProviderId);
      lastL0Brick = brick;
      showL0Preview = true;
      if (navigator?.clipboard?.writeText && brick.markdown) {
        await navigator.clipboard.writeText(brick.markdown).catch(() => {});
      }
      if (mountNow && brick.suggested_path && brick.markdown) {
        try {
          await api.writeFile(brick.suggested_path, brick.markdown, { autoMountHot: true });
          await api.mountFile(brick.suggested_path, "T1");
          showToast(`Mounted L0 Frontier (${brick.estimated_tokens} tok · ${shortSha(brick.sha256)})`);
          if (onRefreshLight) await onRefreshLight();
        } catch {
          showToast(`Copied L0 Frontier (${brick.estimated_tokens} tok · ${shortSha(brick.sha256)}) — workspace read-only`);
        }
      } else {
        showToast(`L0 Frontier copied (${brick.estimated_tokens} tok · ${shortSha(brick.sha256)})`);
      }
      render();
    } catch (err) {
      showToast(`L0 Frontier export failed: ${err.message}`, true);
    }
  }

  async function handleResolve(decisionId, choice) {
    const host = $("mission-control-root");
    const inputs = host ? Array.from(host.querySelectorAll("[data-mc-rationale-for]")) : [];
    const input = inputs.find((el) => el.dataset.mcRationaleFor === decisionId);
    const rationale = stripThinkTracesClient(input?.value || "");
    try {
      const res = await api.resolveMissionControlInbox({ decisionId, choice, rationale, providerId: activeProviderId });
      showToast(`${decisionId} → ${choice.toUpperCase()}${res?.etm_seed?.written ? " + 0600 ETM seed" : ""}`);
      await refresh(activeProviderId);
    } catch (err) {
      showToast(`Inbox resolve failed: ${err.message}`, true);
    }
  }

  function render() {
    const host = $("mission-control-root");
    if (!host) return;
    const snap = state.missionControl;
    if (!snap) {
      host.innerHTML = `<article class="card"><div class="muted-xs">${loading ? "Loading Mission Control…" : "Click Refresh to load active Mission Control plugin."}</div></article>`;
      return;
    }
    const summary = summarizeMissionControlState(snap);
    const plugins = Array.isArray(snap.plugins?.registered) ? snap.plugins.registered : [];
    const providerSelect = plugins.length > 1
      ? `<select id="mc-provider-select" class="select select-sm" aria-label="Active Mission Control plugin">${plugins
          .map((p) => `<option value="${escapeHtml(p.id)}"${p.id === activeProviderId ? " selected" : ""}>${escapeHtml(p.name)} (${escapeHtml(p.id)})</option>`)
          .join("")}</select>`
      : "";
    const l0Html = showL0Preview && lastL0Brick
      ? `<article class="card mc-l0-preview">
          <div class="card-head" style="margin-bottom:8px;">
            <div><h3 class="card-title">L0 Frontier Brick (<code>${escapeHtml(lastL0Brick.brick_id)}</code>)</h3><p class="card-sub mono">${escapeHtml(shortSha(lastL0Brick.sha256))} · ${lastL0Brick.estimated_tokens} / ${lastL0Brick.max_tokens} tok</p></div>
            <div class="popover-row"><button type="button" id="btn-mc-mount-l0" class="btn btn-primary btn-xs">Write &amp; Mount (.kvb)</button><button type="button" id="btn-mc-close-l0" class="btn btn-ghost btn-xs">Hide</button></div>
          </div>
          <pre class="mc-l0-code mono">${cleanEsc(lastL0Brick.markdown || "")}</pre>
        </article>`
      : "";

    host.innerHTML = `
      <div class="mc-topbar card">
        <div class="mc-topbar-left">
          <span id="mc-provider-badge" class="pill ${statusPillClass(summary.providerStatus)}">Plugin: ${escapeHtml(summary.providerName)} · ${escapeHtml(summary.providerStatus)}</span>
          <span class="pill pill-mono">${escapeHtml(snap.schema || "kvdeck.mission_control.v1")}</span>
          ${providerSelect}
        </div>
        <div class="mc-topbar-actions">
          <button type="button" id="btn-mc-copy-l0" class="btn btn-primary btn-sm">Copy / Mount L0 Frontier (.kvb)</button>
          <button type="button" id="btn-mc-refresh" class="btn btn-secondary btn-sm">Refresh</button>
        </div>
      </div>
      ${snap.provider?.note ? `<div class="compat-banner">${cleanEsc(snap.provider.note)}</div>` : ""}
      ${l0Html}
      <article class="card mc-arcs-pinned" aria-label="Goal Ancestry Arc Progress Bars">
        <div class="card-head" style="margin-bottom:10px;">
          <div><h2 class="card-title">Goal Ancestry Arc Progress</h2><p class="card-sub">${cleanEsc(snap.summary?.headline || "")}</p></div>
          <span class="pill pill-mono">${summary.activeArcs} active / ${(snap.arcs || []).length} total</span>
        </div>
        ${renderArcsHtml(snap.arcs || [])}
      </article>
      <div class="mc-grid">
        ${renderInboxPanel(snap.waiting_human || [], Boolean(snap.plugins?.etm_seed_configured))}
        ${renderReadyPanel(snap.ready_frontier || [])}
      </div>
      ${renderTriageAndDonePanel(snap.triage_board || {}, snap.recent_done || [])}
    `;
  }

  function wire() {
    $("mission-control-root")?.addEventListener("click", (ev) => {
      if (ev.target.closest("#btn-mc-refresh")) return void refresh(activeProviderId);
      if (ev.target.closest("#btn-mc-copy-l0")) return void handleCopyOrMountL0(false);
      if (ev.target.closest("#btn-mc-mount-l0")) return void handleCopyOrMountL0(true);
      if (ev.target.closest("#btn-mc-close-l0")) {
        showL0Preview = false;
        return void render();
      }
      const btn = ev.target.closest("[data-mc-resolve-id]");
      if (btn) handleResolve(btn.dataset.mcResolveId, btn.dataset.mcChoice);
    });
    $("mission-control-root")?.addEventListener("change", (ev) => {
      if (ev.target.id === "mc-provider-select") {
        activeProviderId = ev.target.value || null;
        refresh(activeProviderId);
      }
    });
  }

  return { refresh, render, wire, updateSidebarBadge };
}

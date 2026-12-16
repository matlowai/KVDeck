/**
 * Track B3 — Runtime Config & Presets Panel, 75% Context "Wrap & Reflect" Banner,
 * 1-Click "Challenge This Decision" Drawer, and Sensors #5 & #6 Diagnostics.
 *
 * Zero external CDN dependencies; strictly consumes live Studio backend API endpoints
 * via `sdk.config`, `sdk.reflection`, `sdk.kv.healthLint`, and `sdk.router`.
 */

const CHECKPOINT_POLL_MS = 15000;
const CHECKPOINT_DEBOUNCE_MS = 350;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtPct(ratio, digits = 0) {
  const n = Number(ratio);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function fmtTokens(n) {
  const v = Number(n || 0);
  if (!Number.isFinite(v) || v <= 0) return "0";
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return String(Math.round(v));
}

/**
 * Pure helper: compute input step attribute for numeric config fields.
 */
export function stepForConfigField(field) {
  if (!field || field.type === "int") return "1";
  const key = String(field.key || "");
  if (key.includes("threshold") || key.includes("rate") || key.includes("scale") || key.includes("fraction")) {
    return "0.01";
  }
  const minV = Number(field.min);
  const maxV = Number(field.max);
  if (Number.isFinite(minV) && Number.isFinite(maxV) && maxV - minV <= 2) {
    return "0.05";
  }
  return "0.1";
}

/**
 * Pure helper: coerce a DOM input value into the strict JSON type required by `config_registry.py`.
 */
export function coerceConfigFieldValue(field, rawValue) {
  if (!field) return rawValue;
  if (field.type === "bool") return Boolean(rawValue);
  if (field.type === "int") {
    const parsed = Number.parseInt(String(rawValue), 10);
    if (!Number.isFinite(parsed)) {
      throw new Error(`${field.label || field.key} must be an integer`);
    }
    return parsed;
  }
  if (field.type === "float") {
    const parsed = Number.parseFloat(String(rawValue));
    if (!Number.isFinite(parsed)) {
      throw new Error(`${field.label || field.key} must be a finite number`);
    }
    return parsed;
  }
  return String(rawValue ?? "").trim();
}

/**
 * Pure helper: render HTML for the 4-step deliberate Wrap & Reflect rehydrate plan.
 */
export function renderWrapReflectStepsHtml(checkpoint) {
  const plan = checkpoint?.checkpoint_plan;
  if (!plan || !Array.isArray(plan.steps) || !plan.steps.length) return "";
  const preserved = Array.isArray(plan.preserved_brick_ids) ? plan.preserved_brick_ids : [];
  const stepsHtml = plan.steps
    .map(
      (s) => `
      <li class="wrap-reflect-step" data-action-id="${esc(s.action_id)}">
        <span class="wrap-reflect-step-num">${esc(s.step)}</span>
        <div class="wrap-reflect-step-body">
          <div class="wrap-reflect-step-title">${esc(s.title)}</div>
          <div class="wrap-reflect-step-desc">${esc(s.description)}</div>
        </div>
      </li>`
    )
    .join("");
  const bricksHtml = preserved.length
    ? `<div class="wrap-reflect-bricks">
        <span class="wrap-reflect-bricks-lbl">Hot CoW <code>.kvb</code> bricks kept in VRAM (${preserved.length}):</span>
        ${preserved
          .slice(0, 8)
          .map((bid) => `<span class="badge badge-emerald">${esc(bid)}</span>`)
          .join("")}
        ${preserved.length > 8 ? `<span class="badge">+${preserved.length - 8} more</span>` : ""}
      </div>`
    : `<div class="wrap-reflect-bricks">
        <span class="wrap-reflect-bricks-lbl">0 mounted bricks — clean reset ready with zero reprefill penalty.</span>
      </div>`;
  return `<ol class="wrap-reflect-steps">${stepsHtml}</ol>${bricksHtml}`;
}

/**
 * Pure helper: render HTML for Sensor #5 (Brick Health Lint) & Sensor #6 (Envelope Drift).
 */
export function renderSensorsHtml({ lint = null, drift = null, routerStats = null, error = null } = {}) {
  if (error) {
    return `<div class="sensor-error">${esc(error)}</div>`;
  }

  const ls = lint?.summary || {};
  const leaked = Number(ls.total_post_evict_leaked_pages || 0);
  const unaligned = Number(ls.bricks_unaligned_64 || 0);
  const missingPromoter = Number(ls.bricks_missing_promoter_header || 0);
  const lintHealthCls = leaked > 0 ? "badge-danger" : unaligned > 0 || missingPromoter > 0 ? "badge-warn" : "badge-emerald";
  const lintHealthLabel =
    leaked > 0
      ? `${leaked} leaked pg`
      : unaligned > 0 || missingPromoter > 0
        ? "warnings"
        : "clean";
  const lintEntries = Array.isArray(lint?.entries) ? lint.entries : [];

  const dr = drift || {};
  const alerts = Array.isArray(dr.alerts) ? dr.alerts : [];
  const hasCritical = alerts.some((a) => a.severity === "critical");
  const driftBadgeCls = hasCritical ? "badge-danger" : alerts.length > 0 ? "badge-warn" : "badge-emerald";
  const driftBadgeLabel = alerts.length > 0 ? `${alerts.length} alert${alerts.length === 1 ? "" : "s"}` : "nominal";

  const alertsHtml = alerts.length
    ? `<div class="sensor-alerts">
        ${alerts
          .map(
            (a) => `
          <div class="sensor-alert sensor-alert-${esc(a.severity || "warning")}">
            <span class="badge ${a.severity === "critical" ? "badge-danger" : "badge-warn"}">${esc(a.code)}</span>
            <span>${esc(a.message)}</span>
          </div>`
          )
          .join("")}
      </div>`
    : `<div class="a11y-hint">No envelope or rehearsal drift alerts in the current rolling window.</div>`;

  const lintEntriesHtml = lintEntries.length
    ? `<details class="sensor-entries-details">
        <summary>Recent brick health entries (${lintEntries.length})</summary>
        <div class="sensor-entries-list">
          ${lintEntries
            .slice(-6)
            .reverse()
            .map(
              (e) => `
            <div class="sensor-entry-row">
              <code>${esc(e.brick_id || e.helios_brick_id)}</code>
              <span>${esc(e.token_count ?? 0)}t (${esc(e.page_count ?? 0)}p)</span>
              <span class="badge ${e.page_aligned_64 ? "badge-emerald" : "badge-warn"}">${e.page_aligned_64 ? "64-aligned" : "unaligned"}</span>
              ${Number(e.neutralized_special_token_count || 0) > 0 ? `<span class="badge">${esc(e.neutralized_special_token_count)} neut</span>` : ""}
              ${Number(e.post_evict_leaked_pages || 0) > 0 ? `<span class="badge badge-danger">${esc(e.post_evict_leaked_pages)} leaked</span>` : ""}
            </div>`
            )
            .join("")}
        </div>
      </details>`
    : `<div class="a11y-hint">No bricks extracted yet on this adapter session.</div>`;

  const routerHtml = routerStats
    ? `<div class="sensor-router-strip">
        <span class="sensor-mini-title">Sensor #2 · Hippocampal Index</span>
        <span><strong>${esc(routerStats.total_bricks ?? 0)}</strong> bricks</span>
        <span><strong>${esc(routerStats.total_symbols ?? 0)}</strong> symbols</span>
        <span><strong>${esc(routerStats.methylated_bricks ?? 0)}</strong> stale/methylated</span>
      </div>`
    : "";

  return `
    <div class="sensors-grid">
      <div class="sensor-card" data-sensor="brick_health_lint">
        <div class="sensor-card-hdr">
          <span>Sensor #5 · Brick Health Lint</span>
          <span class="badge ${lintHealthCls}">${esc(lintHealthLabel)}</span>
        </div>
        <div class="sensor-kpi-grid">
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Extracted</span><span class="sensor-kpi-val">${esc(ls.total_extracted ?? 0)}</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">64-tok Aligned</span><span class="sensor-kpi-val">${esc(ls.bricks_page_aligned_64 ?? 0)} / ${esc((ls.bricks_page_aligned_64 ?? 0) + unaligned)}</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Promoter Hdr</span><span class="sensor-kpi-val">${esc(ls.bricks_with_promoter_header ?? 0)} ok · ${esc(missingPromoter)} miss</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Neutralized</span><span class="sensor-kpi-val">${esc(ls.total_neutralized_special_tokens ?? 0)}</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Evicted</span><span class="sensor-kpi-val">${esc(ls.total_evicted ?? 0)}</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Leaked Pages</span><span class="sensor-kpi-val ${leaked > 0 ? "sensor-val-danger" : ""}">${esc(leaked)}</span></div>
        </div>
        ${lintEntriesHtml}
      </div>

      <div class="sensor-card" data-sensor="envelope_drift">
        <div class="sensor-card-hdr">
          <span>Sensor #6 · Envelope &amp; Rehearsal Drift</span>
          <span class="badge ${driftBadgeCls}">${esc(driftBadgeLabel)}</span>
        </div>
        <div class="sensor-kpi-grid">
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Runs (Window)</span><span class="sensor-kpi-val">${esc(dr.window_runs ?? 0)} / ${esc(dr.total_runs ?? 0)}</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Rehearsal Rate</span><span class="sensor-kpi-val">${fmtPct(dr.rehearsal_rate ?? 0, 1)} (${esc(dr.rehearsal_count ?? 0)})</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Parse Failures</span><span class="sensor-kpi-val">${fmtPct(dr.parse_failure_rate ?? 0, 1)} (${esc(dr.parse_failure_count ?? 0)}/${esc(dr.parse_attempts ?? 0)})</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Bare Fallbacks</span><span class="sensor-kpi-val">${esc(dr.bare_path_fallback_count ?? 0)}</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Think / Visible</span><span class="sensor-kpi-val">${Number(dr.mean_think_visible_ratio || 0).toFixed(1)}x (max ${Number(dr.max_think_visible_ratio || 0).toFixed(1)}x)</span></div>
          <div class="sensor-kpi"><span class="sensor-kpi-lbl">Cutoffs</span><span class="sensor-kpi-val ${Number(dr.cutoff_count || 0) > 0 ? "sensor-val-danger" : ""}">${esc(dr.cutoff_count ?? 0)}</span></div>
        </div>
        ${alertsHtml}
      </div>
    </div>
    ${routerHtml}
  `;
}

/**
 * Pure helper: render HTML for clean-KV Decision Challenge wave results.
 */
export function renderChallengeBatchHtml(batch) {
  if (!batch || !Array.isArray(batch.waves)) return "";
  const wavesHtml = batch.waves
    .map((wave) => {
      const prompts = Array.isArray(wave.prompts) ? wave.prompts : [];
      const cards = prompts
        .map((p) => {
          const modeKey = `${wave.wave_index}:${p.slot_index}:${p.mode_id}`;
          return `
            <article class="challenge-brief-card" data-mode-id="${esc(p.mode_id)}">
              <div class="challenge-brief-hdr">
                <div class="challenge-brief-title-row">
                  <strong>${esc(p.label)}</strong>
                  <code class="challenge-mode-id">${esc(p.mode_id)}</code>
                  <span class="badge">W${Number(wave.wave_index) + 1} · S${Number(p.slot_index) + 1}</span>
                  ${p.clean_kv ? `<span class="badge badge-emerald">clean-KV</span>` : ""}
                  ${p.writer_think_stripped ? `<span class="badge badge-warn">&lt;think&gt; stripped</span>` : ""}
                </div>
                <button type="button" class="btn btn-xs challenge-copy-btn" data-copy-key="${esc(modeKey)}" title="Copy clean-KV reviewer prompt">Copy Prompt</button>
              </div>
              <div class="challenge-brief-meta">
                <div><span class="challenge-meta-lbl">Deliverable:</span> ${esc(p.core_deliverable)}</div>
                <div><span class="challenge-meta-lbl">Falsifier / Check:</span> ${esc(p.mistake_check)}</div>
              </div>
              <details class="challenge-prompt-details">
                <summary>Inspect isolated clean-KV reviewer prompt</summary>
                <pre class="challenge-prompt-pre">${esc(p.prompt)}</pre>
              </details>
            </article>`;
        })
        .join("");
      return `
        <div class="challenge-wave-block">
          <div class="challenge-wave-hdr">
            <span>C8 Wave ${Number(wave.wave_index) + 1}</span>
            <span class="badge">${esc(wave.slot_count ?? prompts.length)} parallel slot${(wave.slot_count ?? prompts.length) === 1 ? "" : "s"}</span>
          </div>
          <div class="challenge-brief-grid">${cards}</div>
        </div>`;
    })
    .join("");

  return `
    <div class="challenge-batch-summary">
      <div class="challenge-batch-badges">
        <span class="badge badge-emerald">Clean-KV Isolated</span>
        <span class="badge">${esc(batch.mode_pack)}</span>
        <span class="badge">${esc(batch.total_modes)} modes · ${esc(batch.wave_count)} wave${batch.wave_count === 1 ? "" : "s"}</span>
        ${batch.writer_think_stripped ? `<span class="badge badge-warn">Writer &lt;think&gt; scrubbed</span>` : `<span class="badge">0 CoT leakage</span>`}
        <code class="challenge-batch-id">${esc(batch.batch_id)}</code>
      </div>
      ${batch.decision_preview ? `<div class="challenge-decision-preview">Subject: ${esc(batch.decision_preview)}</div>` : ""}
    </div>
    ${wavesHtml}
  `;
}

export function initConfigAndReflectionUI({
  sdk,
  announceLive = () => {},
  showBreadcrumb = () => {},
  syncOverlayInert = () => {},
  getState = () => null,
  refreshShell = async () => {},
}) {
  const $ = (sel) => document.querySelector(sel);

  // --- Runtime Config Drawer State ---
  let configSnapshot = null; // { values, groups, schema, presets }
  let draftValues = {};
  let activeConfigGroup = "all";
  let configPrevFocus = null;
  let configBusy = false;

  // --- Wrap & Reflect Checkpoint State ---
  let lastCheckpoint = null;
  let dismissedCheckpointStatus = null; // null | "recommend_wrap_reflect" | "urgent_wrap_reflect"
  let checkpointExpanded = true;
  let checkpointDebounceTimer = null;
  let checkpointPollTimer = null;
  let checkpointInFlight = false;

  // --- Challenge Decision Modal State ---
  let challengePrevFocus = null;
  let cachedModes = null;
  let lastChallengeBatch = null;
  let promptTextByKey = new Map();
  let challengeBusy = false;

  // =========================================================================
  // 1. Runtime Config & Presets Drawer (`/api/studio/config`, `/config/preset`)
  // =========================================================================

  function setConfigStatus(msg, tone = "muted") {
    const el = $("#config-status-msg");
    if (!el) return;
    el.textContent = String(msg || "");
    el.dataset.tone = tone;
  }

  function getDirtyKeys() {
    if (!configSnapshot?.values) return [];
    const dirty = [];
    for (const f of configSnapshot.schema || []) {
      const saved = configSnapshot.values[f.key];
      const cur = draftValues[f.key];
      if (saved !== cur) dirty.push(f.key);
    }
    return dirty;
  }

  function updateConfigSaveButtonState() {
    const dirty = getDirtyKeys();
    const saveBtn = $("#btn-save-config");
    const resetBtn = $("#btn-reset-config-draft");
    const countBadge = $("#config-dirty-badge");
    if (saveBtn) {
      saveBtn.disabled = configBusy || dirty.length === 0;
      saveBtn.textContent = dirty.length > 0 ? `Save Changes (${dirty.length})` : "Saved";
    }
    if (resetBtn) {
      resetBtn.disabled = configBusy || dirty.length === 0;
    }
    if (countBadge) {
      countBadge.textContent = dirty.length > 0 ? `${dirty.length} unsaved` : "in sync";
      countBadge.className = dirty.length > 0 ? "badge badge-warn" : "badge badge-emerald";
    }
  }

  function renderPresetBar() {
    const sel = $("#config-preset-select");
    const descEl = $("#config-preset-desc");
    const applyBtn = $("#btn-apply-config-preset");
    if (!sel) return;
    const presets = configSnapshot?.presets || {};
    const ids = Object.keys(presets);
    if (!ids.length) {
      sel.innerHTML = `<option value="">No presets available</option>`;
      if (descEl) descEl.textContent = "";
      if (applyBtn) applyBtn.disabled = true;
      return;
    }
    const prev = sel.value;
    sel.innerHTML = ids
      .map((pid) => `<option value="${esc(pid)}">${esc(presets[pid].label || pid)}</option>`)
      .join("");
    if (prev && presets[prev]) {
      sel.value = prev;
    } else if (presets.blackforge_flare_c8_fast) {
      sel.value = "blackforge_flare_c8_fast";
    }
    const cur = presets[sel.value];
    if (descEl) {
      descEl.textContent = cur ? cur.description || "" : "";
    }
    if (applyBtn) applyBtn.disabled = configBusy;
  }

  function renderConfigGroupTabs() {
    const host = $("#config-group-tabs");
    if (!host) return;
    const groups = Array.isArray(configSnapshot?.groups) ? configSnapshot.groups : [];
    const items = [{ id: "all", label: "All" }, ...groups];
    host.innerHTML = items
      .map((g) => {
        const active = g.id === activeConfigGroup;
        const shortLbl =
          g.id === "generation"
            ? "Generation"
            : g.id === "engine"
              ? "Flare Engine"
              : g.id === "agent"
                ? "Agent"
                : g.id === "router"
                  ? "Router Gate"
                  : g.id === "reflection"
                    ? "16-Mode & 75%"
                    : g.label;
        return `<button type="button" class="config-group-tab ${active ? "active" : ""}" role="tab" aria-selected="${active ? "true" : "false"}" data-config-group="${esc(g.id)}" title="${esc(g.label)}">${esc(shortLbl)}</button>`;
      })
      .join("");
  }

  function renderFieldControlHtml(field, value) {
    const inputId = `cfg-field-${field.key}`;
    const unitHtml = field.unit ? `<span class="config-unit">${esc(field.unit)}</span>` : "";
    if (field.type === "bool") {
      return `
        <label class="toggle-inline config-bool-toggle" for="${esc(inputId)}">
          <input type="checkbox" id="${esc(inputId)}" data-config-key="${esc(field.key)}" ${value ? "checked" : ""} />
          <span>${value ? "Enabled" : "Disabled"}</span>
        </label>`;
    }
    if (field.type === "select" && Array.isArray(field.choices)) {
      return `
        <select id="${esc(inputId)}" class="select-compact config-control" data-config-key="${esc(field.key)}">
          ${field.choices
            .map((ch) => `<option value="${esc(ch)}" ${String(value) === String(ch) ? "selected" : ""}>${esc(ch)}</option>`)
            .join("")}
        </select>`;
    }
    if (field.type === "int" || field.type === "float") {
      const minAttr = field.min !== undefined ? `min="${esc(field.min)}"` : "";
      const maxAttr = field.max !== undefined ? `max="${esc(field.max)}"` : "";
      const stepAttr = `step="${stepForConfigField(field)}"`;
      return `
        <div class="config-num-wrap">
          <input type="number" id="${esc(inputId)}" class="input-compact config-control" data-config-key="${esc(field.key)}" value="${esc(value)}" ${minAttr} ${maxAttr} ${stepAttr} />
          ${unitHtml}
        </div>`;
    }
    return `
      <div class="config-num-wrap">
        <input type="text" id="${esc(inputId)}" class="input-compact config-control" data-config-key="${esc(field.key)}" value="${esc(value)}" />
        ${unitHtml}
      </div>`;
  }

  function renderConfigGroups() {
    const host = $("#config-groups-host");
    if (!host) return;
    if (!configSnapshot) {
      host.innerHTML = `<div class="a11y-hint">Loading runtime configuration schema…</div>`;
      return;
    }
    const groups = Array.isArray(configSnapshot.groups) ? configSnapshot.groups : [];
    const schema = Array.isArray(configSnapshot.schema) ? configSnapshot.schema : [];
    const visibleGroups = activeConfigGroup === "all" ? groups : groups.filter((g) => g.id === activeConfigGroup);

    host.innerHTML = visibleGroups
      .map((grp) => {
        const fields = schema.filter((f) => f.group === grp.id);
        if (!fields.length) return "";
        const rowsHtml = fields
          .map((f) => {
            const val = f.key in draftValues ? draftValues[f.key] : f.default;
            const isDirty = configSnapshot.values?.[f.key] !== val;
            return `
              <div class="config-field-row ${isDirty ? "is-dirty" : ""}" data-field-key="${esc(f.key)}">
                <div class="config-field-meta">
                  <div class="config-field-hdr">
                    <label for="cfg-field-${esc(f.key)}">${esc(f.label)}</label>
                    <span class="badge ${f.requires_restart ? "badge-warn" : "badge-emerald"}">${f.requires_restart ? "restart" : "live"}</span>
                  </div>
                  <div class="a11y-hint">${esc(f.description || "")}</div>
                </div>
                <div class="config-field-input">
                  ${renderFieldControlHtml(f, val)}
                </div>
              </div>`;
          })
          .join("");
        return `
          <section class="config-group-section" data-group-id="${esc(grp.id)}">
            <h3 class="config-group-title">${esc(grp.label)}</h3>
            <div class="config-field-list">${rowsHtml}</div>
          </section>`;
      })
      .join("");
    updateConfigSaveButtonState();
  }

  async function refreshConfig({ announce = false } = {}) {
    try {
      setConfigStatus("Loading configuration…", "muted");
      const snap = await sdk.config.get();
      configSnapshot = snap;
      draftValues = { ...(snap?.values || {}) };
      renderPresetBar();
      renderConfigGroupTabs();
      renderConfigGroups();
      setConfigStatus("Synced with Studio config registry.", "ok");
      if (announce) announceLive("Runtime configuration refreshed.");
      return snap;
    } catch (err) {
      setConfigStatus(`Could not load config: ${err?.message || err}`, "error");
      return null;
    }
  }

  async function saveConfigDraft() {
    if (!configSnapshot || configBusy) return;
    const dirtyKeys = getDirtyKeys();
    if (!dirtyKeys.length) return;
    const schemaByKey = new Map((configSnapshot.schema || []).map((f) => [f.key, f]));
    const patch = {};
    try {
      for (const key of dirtyKeys) {
        patch[key] = coerceConfigFieldValue(schemaByKey.get(key), draftValues[key]);
      }
    } catch (err) {
      setConfigStatus(String(err?.message || err), "error");
      return;
    }
    configBusy = true;
    updateConfigSaveButtonState();
    setConfigStatus("Saving configuration…", "muted");
    try {
      const res = await sdk.config.update(patch);
      configSnapshot = {
        values: res.values || configSnapshot.values,
        groups: res.groups || configSnapshot.groups,
        schema: res.schema || configSnapshot.schema,
        presets: res.presets || configSnapshot.presets,
      };
      draftValues = { ...(configSnapshot.values || {}) };
      renderConfigGroups();
      const liveCnt = Array.isArray(res.applied_live) ? res.applied_live.length : 0;
      const restartKeys = Array.isArray(res.requires_restart) ? res.requires_restart : [];
      const summary =
        restartKeys.length > 0
          ? `Saved (${liveCnt} applied live; restart required for: ${restartKeys.join(", ")}).`
          : `Saved & applied live (${liveCnt} setting${liveCnt === 1 ? "" : "s"}).`;
      setConfigStatus(summary, restartKeys.length > 0 ? "warn" : "ok");
      showBreadcrumb(summary);
      announceLive(summary);
      await refreshShell().catch(() => {});
      await refreshCheckpoint({ force: true }).catch(() => {});
    } catch (err) {
      setConfigStatus(`Save failed: ${err?.message || err}`, "error");
    } finally {
      configBusy = false;
      updateConfigSaveButtonState();
    }
  }

  async function applySelectedPreset() {
    const sel = $("#config-preset-select");
    const presetId = sel?.value;
    if (!presetId || configBusy) return;
    configBusy = true;
    updateConfigSaveButtonState();
    setConfigStatus(`Applying preset ${presetId}…`, "muted");
    try {
      const res = await sdk.config.applyPreset(presetId);
      configSnapshot = {
        values: res.values || configSnapshot?.values || {},
        groups: res.groups || configSnapshot?.groups || [],
        schema: res.schema || configSnapshot?.schema || [],
        presets: res.presets || configSnapshot?.presets || {},
      };
      draftValues = { ...(configSnapshot.values || {}) };
      renderPresetBar();
      renderConfigGroups();
      const restartKeys = Array.isArray(res.requires_restart) ? res.requires_restart : [];
      const label = configSnapshot.presets?.[presetId]?.label || presetId;
      const msg =
        restartKeys.length > 0
          ? `Applied preset "${label}" (engine restart needed for: ${restartKeys.join(", ")}).`
          : `Applied preset "${label}" live.`;
      setConfigStatus(msg, restartKeys.length > 0 ? "warn" : "ok");
      showBreadcrumb(msg);
      announceLive(msg);
      await refreshShell().catch(() => {});
      await refreshCheckpoint({ force: true }).catch(() => {});
    } catch (err) {
      setConfigStatus(`Preset failed: ${err?.message || err}`, "error");
    } finally {
      configBusy = false;
      updateConfigSaveButtonState();
    }
  }

  function openConfigDrawer(focusGroup = null) {
    const ov = $("#config-drawer-overlay");
    if (!ov) return;
    configPrevFocus = document.activeElement;
    if (focusGroup) {
      activeConfigGroup = focusGroup;
    }
    ov.classList.remove("hidden");
    syncOverlayInert();
    refreshConfig().catch(() => {});
    ($("#config-preset-select") || $("#btn-close-config"))?.focus();
  }

  function closeConfigDrawer() {
    const ov = $("#config-drawer-overlay");
    if (!ov || ov.classList.contains("hidden")) return;
    ov.classList.add("hidden");
    syncOverlayInert();
    if (configPrevFocus && typeof configPrevFocus.focus === "function" && document.contains(configPrevFocus)) {
      configPrevFocus.focus();
    }
    configPrevFocus = null;
  }

  // =========================================================================
  // 2. 75% Context "Wrap & Reflect" Soft-Trigger Banner & Status Pill
  // =========================================================================

  function renderCheckpointUI(cp) {
    lastCheckpoint = cp || null;
    const pill = $("#wrap-reflect-pill");
    const banner = $("#wrap-reflect-banner");
    const utilPct = Number(cp?.utilization_pct ?? 0);
    const remPct = Number(cp?.remaining_pct ?? 1);
    const threshPct = Number(cp?.wrap_reflect_threshold_pct ?? 0.75);
    const status = String(cp?.status || "ok");
    const shouldWrap = Boolean(cp?.should_wrap_reflect);

    if (pill) {
      pill.classList.remove("wrap-pill-ok", "wrap-pill-warn", "wrap-pill-urgent");
      if (!cp) {
        pill.textContent = "Ctx —";
        pill.classList.add("wrap-pill-ok");
        pill.title = "Context Wrap & Reflect soft-trigger status";
      } else if (status === "urgent_wrap_reflect") {
        pill.textContent = `🔴 ${fmtPct(utilPct, 0)} Urgent Wrap`;
        pill.classList.add("wrap-pill-urgent");
        pill.title = `Context at ${fmtPct(utilPct, 1)} (${fmtTokens(cp.active_tokens)} / ${fmtTokens(cp.n_ctx)}) — urgent Wrap & Reflect recommended`;
      } else if (shouldWrap) {
        pill.textContent = `⚠ ${fmtPct(utilPct, 0)} Wrap & Reflect`;
        pill.classList.add("wrap-pill-warn");
        pill.title = `Context reached ${fmtPct(threshPct, 0)} soft-trigger (${fmtPct(remPct, 1)} remaining) — click for 4-step rehydrate plan`;
      } else {
        pill.textContent = `Ctx ${fmtPct(utilPct, 0)}`;
        pill.classList.add("wrap-pill-ok");
        pill.title = `Context fill ${fmtPct(utilPct, 1)} (${fmtTokens(cp.active_tokens)} / ${fmtTokens(cp.n_ctx)}) · Wrap & Reflect soft-trigger at ${fmtPct(threshPct, 0)}`;
      }
    }

    if (!banner) return;

    // Auto-clear dismissal if we dropped back to ok or escalated to urgent
    if (!shouldWrap) {
      dismissedCheckpointStatus = null;
      banner.classList.add("hidden");
      return;
    }
    if (dismissedCheckpointStatus && dismissedCheckpointStatus === status) {
      banner.classList.add("hidden");
      return;
    }
    if (status === "urgent_wrap_reflect" && dismissedCheckpointStatus === "recommend_wrap_reflect") {
      dismissedCheckpointStatus = null;
    }

    banner.classList.remove("hidden", "wrap-banner-warn", "wrap-banner-urgent");
    banner.classList.add(status === "urgent_wrap_reflect" ? "wrap-banner-urgent" : "wrap-banner-warn");

    const titleEl = $("#wrap-reflect-title");
    const metaEl = $("#wrap-reflect-meta");
    const stepsHost = $("#wrap-reflect-plan-body");
    const toggleBtn = $("#btn-wrap-toggle-plan");

    if (titleEl) {
      titleEl.textContent =
        status === "urgent_wrap_reflect"
          ? `Urgent Context Checkpoint (${fmtPct(utilPct, 0)} full · ${fmtPct(remPct, 0)} remaining)`
          : `${fmtPct(threshPct, 0)} Wrap & Reflect Soft-Trigger (${fmtPct(utilPct, 0)} full · ${fmtPct(remPct, 0)} remaining)`;
    }
    if (metaEl) {
      metaEl.textContent = `${fmtTokens(cp.active_tokens)} / ${fmtTokens(cp.n_ctx)} tokens · Deliberate 4-step rehydrate preserves hot CoW .kvb bricks`;
    }
    if (stepsHost) {
      stepsHost.innerHTML = renderWrapReflectStepsHtml(cp);
      stepsHost.classList.toggle("hidden", !checkpointExpanded);
    }
    if (toggleBtn) {
      toggleBtn.textContent = checkpointExpanded ? "Hide 4-Step Plan" : "Show 4-Step Plan";
      toggleBtn.setAttribute("aria-expanded", checkpointExpanded ? "true" : "false");
    }
  }

  async function refreshCheckpoint({ activeTokens = null, nCtx = null, modePack = null } = {}) {
    if (checkpointInFlight) return lastCheckpoint;
    checkpointInFlight = true;
    try {
      const st = getState();
      const threadId = st?.activeThreadId || null;
      const res = await sdk.reflection.checkpoint({
        activeTokens,
        nCtx,
        threadId,
        modePack,
      });
      renderCheckpointUI(res);
      return res;
    } catch {
      // Graceful fallback when backend is offline or restarting
      return lastCheckpoint;
    } finally {
      checkpointInFlight = false;
    }
  }

  function scheduleCheckpointRefresh() {
    if (checkpointDebounceTimer) clearTimeout(checkpointDebounceTimer);
    checkpointDebounceTimer = setTimeout(() => {
      checkpointDebounceTimer = null;
      refreshCheckpoint().catch(() => {});
    }, CHECKPOINT_DEBOUNCE_MS);
  }

  // =========================================================================
  // 3. 1-Click "Challenge This Decision" Drawer + Sensors #5 & #6 Diagnostics
  // =========================================================================

  function setChallengeStatus(msg, tone = "muted") {
    const el = $("#challenge-status-msg");
    if (!el) return;
    el.textContent = String(msg || "");
    el.dataset.tone = tone;
  }

  function renderModePackPreview() {
    const host = $("#challenge-modes-preview");
    const packSel = $("#challenge-mode-pack");
    if (!host || !packSel) return;
    const pack = packSel.value || "4-core";
    const coreSet = new Set(["abductive", "counterfactual", "adversarial", "inversion"]);
    const modes = Array.isArray(cachedModes?.modes) ? cachedModes.modes : [];
    if (!modes.length) {
      host.innerHTML =
        pack === "16-full"
          ? `<span class="a11y-hint">16 canonical modes across 2 parallel C8 waves (8 + 8 clean-KV reviewers).</span>`
          : `<span class="a11y-hint">4 core modes in 1 wave: Abductive, Counterfactual, Adversarial, Inversion.</span>`;
      return;
    }
    const activeModes = pack === "16-full" ? modes : modes.filter((m) => coreSet.has(m.mode_id));
    host.innerHTML = activeModes
      .map(
        (m) =>
          `<span class="challenge-mode-chip" title="${esc(m.core_deliverable)} — Check: ${esc(m.mistake_check)}">${esc(m.label)}</span>`
      )
      .join("");
  }

  async function refreshSensors() {
    const host = $("#challenge-sensors-panel");
    if (!host) return;
    host.innerHTML = `<div class="a11y-hint">Querying Sensor #5 (Brick Health Lint) &amp; Sensor #6 (Envelope Drift)…</div>`;
    try {
      const [lintRes, driftRes, routerRes] = await Promise.all([
        sdk.kv.healthLint(25).catch(() => null),
        sdk.reflection.drift({ includeSamples: true, limit: 20 }).catch(() => null),
        sdk.router.stats().catch(() => null),
      ]);
      if (!lintRes && !driftRes) {
        host.innerHTML = renderSensorsHtml({ error: "Sensors unavailable (backend offline)." });
        return;
      }
      host.innerHTML = renderSensorsHtml({
        lint: lintRes,
        drift: driftRes,
        routerStats: routerRes,
      });
    } catch (err) {
      host.innerHTML = renderSensorsHtml({ error: `Sensor query failed: ${err?.message || err}` });
    }
  }

  async function loadReflectionModes() {
    if (cachedModes) {
      renderModePackPreview();
      return cachedModes;
    }
    try {
      cachedModes = await sdk.reflection.modes();
      renderModePackPreview();
      return cachedModes;
    } catch {
      renderModePackPreview();
      return null;
    }
  }

  async function runDecisionChallenge(ev) {
    if (ev) ev.preventDefault();
    if (challengeBusy) return;
    const decInput = $("#challenge-decision-input");
    const ctxInput = $("#challenge-context-input");
    const evInput = $("#challenge-evidence-input");
    const packSel = $("#challenge-mode-pack");
    const resultsHost = $("#challenge-results");
    const runBtn = $("#btn-run-challenge");

    const decision = String(decInput?.value || "").trim();
    if (!decision) {
      setChallengeStatus("Enter a decision, hypothesis, or patch summary to challenge.", "error");
      decInput?.focus();
      return;
    }
    const modePack = String(packSel?.value || "4-core");

    challengeBusy = true;
    if (runBtn) runBtn.disabled = true;
    setChallengeStatus(`Building clean-KV ${modePack} reviewer briefs…`, "muted");
    try {
      const batch = await sdk.reflection.challenge({
        decision,
        contextSummary: String(ctxInput?.value || "").trim(),
        evidence: String(evInput?.value || "").trim(),
        modePack,
        waveSize: 8,
      });
      lastChallengeBatch = batch;
      promptTextByKey.clear();
      for (const w of batch.waves || []) {
        for (const p of w.prompts || []) {
          promptTextByKey.set(`${w.wave_index}:${p.slot_index}:${p.mode_id}`, p.prompt || "");
        }
      }
      if (resultsHost) {
        resultsHost.innerHTML = renderChallengeBatchHtml(batch);
      }
      const msg = `Generated ${batch.total_modes} clean-KV reviewer briefs across ${batch.wave_count} C8 wave${batch.wave_count === 1 ? "" : "s"} (${batch.mode_pack}).`;
      setChallengeStatus(msg, "ok");
      showBreadcrumb(msg);
      announceLive(msg);
    } catch (err) {
      setChallengeStatus(`Challenge failed: ${err?.message || err}`, "error");
    } finally {
      challengeBusy = false;
      if (runBtn) runBtn.disabled = false;
    }
  }

  function seedChallengeContextIfEmpty() {
    const decInput = $("#challenge-decision-input");
    const ctxInput = $("#challenge-context-input");
    const st = getState();
    if (decInput && !decInput.value.trim()) {
      const chatDraft = String($("#chat-input")?.value || "").trim();
      if (chatDraft) {
        decInput.value = chatDraft;
      } else {
        const msgs = Array.isArray(st?.activeThread?.messages) ? st.activeThread.messages : [];
        const lastAssistant = [...msgs].reverse().find((m) => m.role === "assistant" && m.content);
        if (lastAssistant) {
          decInput.value = String(lastAssistant.content).slice(0, 600);
        }
      }
    }
    if (ctxInput && !ctxInput.value.trim()) {
      const bricks = Array.isArray(st?.activeBricks) ? st.activeBricks : [];
      if (bricks.length) {
        ctxInput.value = `Mounted GPU KV bricks (${bricks.length}): ${bricks
          .slice(0, 10)
          .map((b) => b.file || b.title || b.id)
          .join(", ")}`;
      }
    }
  }

  function openChallengeModal({ decision = null, modePack = null } = {}) {
    const ov = $("#challenge-drawer-overlay");
    if (!ov) return;
    challengePrevFocus = document.activeElement;
    const decInput = $("#challenge-decision-input");
    const packSel = $("#challenge-mode-pack");
    if (decision && decInput) decInput.value = String(decision);
    if (modePack && packSel && (modePack === "4-core" || modePack === "16-full")) {
      packSel.value = modePack;
    } else if (configSnapshot?.values?.reflection_default_mode_pack && packSel) {
      packSel.value = configSnapshot.values.reflection_default_mode_pack;
    }
    seedChallengeContextIfEmpty();
    ov.classList.remove("hidden");
    syncOverlayInert();
    loadReflectionModes().catch(() => {});
    refreshSensors().catch(() => {});
    (decInput || $("#btn-close-challenge"))?.focus();
  }

  function closeChallengeModal() {
    const ov = $("#challenge-drawer-overlay");
    if (!ov || ov.classList.contains("hidden")) return;
    ov.classList.add("hidden");
    syncOverlayInert();
    if (challengePrevFocus && typeof challengePrevFocus.focus === "function" && document.contains(challengePrevFocus)) {
      challengePrevFocus.focus();
    }
    challengePrevFocus = null;
  }

  // =========================================================================
  // 4. DOM Event Wiring
  // =========================================================================

  function wireEvents() {
    // Config Drawer triggers
    $("#btn-config-drawer")?.addEventListener("click", () => openConfigDrawer());
    $("#btn-close-config")?.addEventListener("click", () => closeConfigDrawer());
    $("#btn-config-done")?.addEventListener("click", () => closeConfigDrawer());
    $("#btn-refresh-config")?.addEventListener("click", () => refreshConfig({ announce: true }));
    $("#btn-save-config")?.addEventListener("click", () => saveConfigDraft());
    $("#btn-reset-config-draft")?.addEventListener("click", () => {
      if (!configSnapshot?.values) return;
      draftValues = { ...configSnapshot.values };
      renderConfigGroups();
      setConfigStatus("Reverted unsaved draft edits.", "muted");
    });
    $("#btn-apply-config-preset")?.addEventListener("click", () => applySelectedPreset());
    $("#config-preset-select")?.addEventListener("change", () => {
      const sel = $("#config-preset-select");
      const descEl = $("#config-preset-desc");
      const cur = configSnapshot?.presets?.[sel?.value];
      if (descEl) descEl.textContent = cur ? cur.description || "" : "";
    });
    $("#config-group-tabs")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-config-group]");
      if (!btn) return;
      activeConfigGroup = btn.dataset.configGroup || "all";
      renderConfigGroupTabs();
      renderConfigGroups();
    });
    $("#config-groups-host")?.addEventListener("input", (ev) => {
      const ctrl = ev.target.closest("[data-config-key]");
      if (!ctrl || !configSnapshot?.schema) return;
      const key = ctrl.dataset.configKey;
      const field = configSnapshot.schema.find((f) => f.key === key);
      if (!field) return;
      if (field.type === "bool") {
        draftValues[key] = Boolean(ctrl.checked);
        const span = ctrl.parentElement?.querySelector("span");
        if (span) span.textContent = ctrl.checked ? "Enabled" : "Disabled";
      } else if (field.type === "int") {
        const parsed = Number.parseInt(ctrl.value, 10);
        draftValues[key] = Number.isFinite(parsed) ? parsed : ctrl.value;
      } else if (field.type === "float") {
        const parsed = Number.parseFloat(ctrl.value);
        draftValues[key] = Number.isFinite(parsed) ? parsed : ctrl.value;
      } else {
        draftValues[key] = ctrl.value;
      }
      const row = ctrl.closest(".config-field-row");
      if (row) row.classList.toggle("is-dirty", configSnapshot.values?.[key] !== draftValues[key]);
      updateConfigSaveButtonState();
    });
    $("#config-groups-host")?.addEventListener("change", (ev) => {
      const ctrl = ev.target.closest("[data-config-key]");
      if (!ctrl || !configSnapshot?.schema) return;
      const key = ctrl.dataset.configKey;
      const field = configSnapshot.schema.find((f) => f.key === key);
      if (!field) return;
      if (field.type === "bool") {
        draftValues[key] = Boolean(ctrl.checked);
        const span = ctrl.parentElement?.querySelector("span");
        if (span) span.textContent = ctrl.checked ? "Enabled" : "Disabled";
      } else if (field.type === "select") {
        draftValues[key] = ctrl.value;
      }
      const row = ctrl.closest(".config-field-row");
      if (row) row.classList.toggle("is-dirty", configSnapshot.values?.[key] !== draftValues[key]);
      updateConfigSaveButtonState();
    });
    $("#config-drawer-overlay")?.addEventListener("click", (ev) => {
      if (ev.target === $("#config-drawer-overlay")) closeConfigDrawer();
    });
    $("#config-drawer-overlay")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        closeConfigDrawer();
      }
    });

    // Wrap & Reflect Banner & Pill triggers
    $("#wrap-reflect-pill")?.addEventListener("click", () => {
      if (lastCheckpoint?.should_wrap_reflect) {
        dismissedCheckpointStatus = null;
        checkpointExpanded = true;
        renderCheckpointUI(lastCheckpoint);
      } else {
        openConfigDrawer("reflection");
      }
    });
    $("#btn-wrap-toggle-plan")?.addEventListener("click", () => {
      checkpointExpanded = !checkpointExpanded;
      renderCheckpointUI(lastCheckpoint);
    });
    $("#btn-wrap-challenge")?.addEventListener("click", () => {
      openChallengeModal({ modePack: lastCheckpoint?.checkpoint_plan?.mode_pack || null });
    });
    $("#btn-wrap-config")?.addEventListener("click", () => {
      openConfigDrawer("reflection");
    });
    $("#btn-wrap-dismiss")?.addEventListener("click", () => {
      if (lastCheckpoint?.status) {
        dismissedCheckpointStatus = lastCheckpoint.status;
      }
      $("#wrap-reflect-banner")?.classList.add("hidden");
    });

    // Challenge This Decision Modal triggers
    $("#btn-challenge-decision")?.addEventListener("click", () => openChallengeModal());
    $("#btn-close-challenge")?.addEventListener("click", () => closeChallengeModal());
    $("#btn-challenge-done")?.addEventListener("click", () => closeChallengeModal());
    $("#btn-refresh-sensors")?.addEventListener("click", () => refreshSensors());
    $("#challenge-mode-pack")?.addEventListener("change", () => renderModePackPreview());
    $("#challenge-decision-form")?.addEventListener("submit", (ev) => runDecisionChallenge(ev));
    $("#challenge-results")?.addEventListener("click", async (ev) => {
      const btn = ev.target.closest(".challenge-copy-btn");
      if (!btn) return;
      const key = btn.dataset.copyKey;
      const txt = promptTextByKey.get(key) || "";
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        const orig = btn.textContent;
        btn.textContent = "Copied ✓";
        setTimeout(() => {
          btn.textContent = orig;
        }, 1200);
      } catch {
        showBreadcrumb("Clipboard copy unavailable in this browser context.");
      }
    });
    $("#challenge-drawer-overlay")?.addEventListener("click", (ev) => {
      if (ev.target === $("#challenge-drawer-overlay")) closeChallengeModal();
    });
    $("#challenge-drawer-overlay")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        closeChallengeModal();
      }
    });
  }

  wireEvents();

  // Initial background sync + gentle checkpoint polling
  refreshCheckpoint().catch(() => {});
  checkpointPollTimer = setInterval(() => {
    refreshCheckpoint().catch(() => {});
  }, CHECKPOINT_POLL_MS);

  if (typeof window !== "undefined") {
    window.addEventListener(
      "beforeunload",
      () => {
        if (checkpointPollTimer) clearInterval(checkpointPollTimer);
        if (checkpointDebounceTimer) clearTimeout(checkpointDebounceTimer);
      },
      { once: true }
    );
  }

  return {
    openConfigDrawer,
    closeConfigDrawer,
    openChallengeModal,
    closeChallengeModal,
    refreshConfig,
    refreshCheckpoint,
    refreshSensors,
    onStateSync: () => {
      scheduleCheckpointRefresh();
    },
    getLastCheckpoint: () => lastCheckpoint,
    getLastChallengeBatch: () => lastChallengeBatch,
  };
}

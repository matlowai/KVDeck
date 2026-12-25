/**
 * KVDeck Studio v2 — Layer 1 Kernel Guardrails & Security Audit Panel
 *
 * Mounts cleanly into `... More -> Guardrails & Audit` (#door-guardrails)
 * and renders a compact summary inside `Settings -> Agent & Pipeline`.
 */
import { api } from "./api_client.js";
import { computeWebMCPPolicyCounts } from "./webmcp.js";
import { escapeHtml, showToast } from "./utils.js";

/** Pure helper: immutably apply a Guardrail policy mutation using canonical `default_file_mode`. */
export function buildUpdatedGuardrailPolicy(
  currentPolicy = {},
  { defaultMode = null, addRule = null, removeRuleIndex = null, addDenyTag = null, removeDenyTag = null } = {},
) {
  const curMode = String(currentPolicy.default_file_mode || currentPolicy.default_mode || "rw").toLowerCase();
  const effMode = defaultMode === "ro" || defaultMode === "rw" ? defaultMode : curMode === "ro" ? "ro" : "rw";
  const next = {
    ...currentPolicy,
    default_file_mode: effMode,
    default_mode: effMode,
    rules: Array.isArray(currentPolicy.rules) ? currentPolicy.rules.map((r) => ({ ...r })) : [],
    deny_tags: Array.isArray(currentPolicy.deny_tags) ? [...currentPolicy.deny_tags] : ["secret", "private"],
  };
  if (addRule && String(addRule.glob || addRule.pattern || "").trim()) {
    const pattern = String(addRule.glob || addRule.pattern).trim();
    const mode = ["ro", "rw", "deny"].includes(addRule.mode) ? addRule.mode : "deny";
    next.rules.push({ pattern, glob: pattern, mode });
  }
  if (Number.isInteger(removeRuleIndex) && removeRuleIndex >= 0 && removeRuleIndex < next.rules.length) {
    next.rules.splice(removeRuleIndex, 1);
  }
  if (addDenyTag && String(addDenyTag).trim()) {
    const tag = String(addDenyTag).trim().toLowerCase();
    if (!next.deny_tags.includes(tag)) next.deny_tags.push(tag);
  }
  if (removeDenyTag) {
    next.deny_tags = next.deny_tags.filter((t) => t !== removeDenyTag);
  }
  return next;
}

/** Hidden files that another program renamed, and names in the rules that fit no file any more. Empty: nothing to say. */
export function foundFilesHtml(found) {
  const followed = found?.followed || [];
  const gone = found?.no_file || [];
  if (!followed.length && !gone.length) return "";
  const rows = [
    ...(followed.length > 2 ? [`
      <div class="fact-row">
        <div>${followed.length} files</div>
        <button type="button" class="btn btn-secondary btn-xs" data-gr-show-all>Show them</button>
      </div>`] : []),
    ...followed.map((f) => `
      <div class="fact-row">
        <div>${escapeHtml(f.text)}</div>
        <button type="button" class="btn btn-secondary btn-xs" data-gr-show="${escapeHtml(f.path)}">Show it</button>
      </div>`),
    ...gone.map((g) => `
      <div class="fact-row">
        <div>${escapeHtml(g.now.length ? `No file is named ${g.rule} now. The rule goes on for ${g.now.slice(0, 2).join(", ")}${g.now.length > 2 ? ` and ${g.now.length - 2} more` : ""}.` : `No file is named ${g.rule} now, so this rule hides nothing. If the file has another name, add a rule for that.`)}</div>
      </div>`),
  ];
  return `
    <div class="subcard" style="margin-top:10px;">
      <div class="subcard-title"><span>Hidden files under another name</span></div>
      <div class="item-list">${rows.join("")}</div>
    </div>`;
}

export function createGuardrailsController({ state, getWebMCPTools = () => [] } = {}) {
  const $ = (id) => document.getElementById(id);
  let lastPayload = null;

  async function refresh() {
    try {
      lastPayload = await api.getGuardrails();
      state.guardrailsData = lastPayload;
      renderDoor();
      return lastPayload;
    } catch (err) {
      const host = $("guardrails-door-body");
      if (host) {
        host.innerHTML = `<div class="muted-xs">Guardrails unavailable: ${escapeHtml(err.message)}</div>`;
      }
      return null;
    }
  }

  async function savePolicy(nextPolicy, toastMsg = "Guardrails policy updated") {
    try {
      const payloadToSend = { ...nextPolicy };
      delete payloadToSend.default_mode;
      const res = await api.updateGuardrails({ policy: payloadToSend });
      if (!res || res.ok === false || !res.policy) {
        throw new Error(res?.error || "Server did not return verified policy");
      }
      const reqMode = String(payloadToSend.default_file_mode || "").toLowerCase();
      const gotMode = String(res.policy.default_file_mode || "").toLowerCase();
      if (reqMode && gotMode && reqMode !== gotMode) {
        lastPayload = { ...lastPayload, policy: res.policy, summary: res.summary || lastPayload?.summary };
        state.guardrailsData = lastPayload;
        renderDoor();
        showToast(`Guardrail mismatch: requested ${reqMode}, server enforced ${gotMode}`, true);
        return;
      }
      lastPayload = { ...lastPayload, policy: res.policy, summary: res.summary || lastPayload?.summary };
      state.guardrailsData = lastPayload;
      renderDoor();
      showToast(toastMsg);
      refresh(); // which rules fit a file can be another answer now
    } catch (err) {
      showToast(`Guardrail update failed: ${err.message}`, true);
    }
  }

  function renderDoor() {
    const host = $("guardrails-door-body");
    if (!host) return;
    const payload = lastPayload || state.guardrailsData;
    if (!payload) {
      host.innerHTML = `<div class="muted-xs">Loading Layer 1 kernel guardrails…</div>`;
      return;
    }
    const pol = payload.policy || {};
    const summary = payload.summary || {};
    const audit = Array.isArray(payload.recent_audit) ? payload.recent_audit : [];
    const defaultMode = String(pol.default_file_mode || summary.default_file_mode || pol.default_mode || "rw").toLowerCase();
    const rules = Array.isArray(pol.rules) ? pol.rules : [];
    const denyPatterns = Array.isArray(summary.deny_patterns) ? summary.deny_patterns : [];
    const denyTags = Array.isArray(pol.deny_tags) ? pol.deny_tags : summary.deny_tags || [];
    const webmcpCounts = computeWebMCPPolicyCounts(getWebMCPTools(), pol);
    const webmcpScopeLabel = webmcpCounts.evaluatedByServer ? "Workspace policy" : "Declared tool risks · Waiting for policy evaluation";

    host.innerHTML = `
      <div class="layer-grid">
        <article class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Kernel File Access Default Mode</h2>
              <p class="card-sub">Enforced in Layer 1 kernel before any agent tool or iframe skin sees a path.</p>
              <p class="card-sub">${escapeHtml(summary.agent_writes || "")}</p>
            </div>
            <div class="popover-row">
              <button type="button" class="chip-btn${defaultMode === "ro" ? " is-active" : ""}" data-gr-mode="ro">ro (Read-Only)</button>
              <button type="button" class="chip-btn${defaultMode === "rw" ? " is-active" : ""}" data-gr-mode="rw">rw (Read-Write)</button>
            </div>
          </div>

          <div class="subcard" style="margin-top:10px;">
            <div class="subcard-title"><span>Quick Rule Add</span><span class="pill pill-mono">${rules.length} custom</span></div>
            <form id="gr-add-rule-form" class="form-row">
              <input id="gr-rule-glob" class="input" placeholder="glob pattern (e.g. secrets/** or *.env)" required />
              <select id="gr-rule-mode" class="select select-sm" aria-label="Rule access mode">
                <option value="deny" selected>deny</option>
                <option value="ro">ro</option>
                <option value="rw">rw</option>
              </select>
              <button type="submit" class="btn btn-primary btn-sm">Add Rule</button>
            </form>
            <div class="item-list" style="margin-top:8px;">
              ${
                rules.length
                  ? rules
                      .map(
                        (r, i) => `
                  <div class="fact-row">
                    <div><span class="fact-key mono">${escapeHtml(r.pattern || r.glob || "")}</span> · <span class="pill pill-mono">${escapeHtml(r.mode || "deny")}</span></div>
                    <button type="button" class="btn btn-danger-ghost btn-xs" data-gr-del-rule="${i}">Remove</button>
                  </div>`,
                      )
                      .join("")
                  : `<div class="muted-xs">No custom workspace rules yet. Floor deny patterns remain enforced.</div>`
              }
            </div>
          </div>

          ${foundFilesHtml(payload.found)}

          <div class="subcard" style="margin-top:10px;">
            <div class="subcard-title"><span>Deny Patterns &amp; Deny Tags</span><span class="pill pill-amber">${denyTags.length} tags</span></div>
            <div class="muted-xs mono" style="margin-bottom:6px;">Floor deny patterns: ${escapeHtml(denyPatterns.slice(0, 8).join(", ") || "kernel defaults")}</div>
            <div class="webmcp-policy-row" style="margin-bottom:8px;">
              ${denyTags.map((t) => `<span class="pill pill-amber mono">#${escapeHtml(t)}</span>`).join("")}
            </div>
            <form id="gr-add-tag-form" class="form-row">
              <input id="gr-deny-tag-input" class="input" placeholder="Add deny tag (e.g. spoiler_locked)" />
              <button type="submit" class="btn btn-secondary btn-sm">Add Tag</button>
            </form>
          </div>
        </article>

        <article class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">WebMCP Policy &amp; Security Audit</h2>
              <p class="card-sub">${escapeHtml(webmcpScopeLabel)} — recent server audit decisions shown below.</p>
            </div>
            <div class="webmcp-policy-row">
              <span class="pill pill-emerald">auto: ${webmcpCounts.auto}</span>
              <span class="pill pill-amber">confirm: ${webmcpCounts.confirm}</span>
              <span class="pill">deny: ${webmcpCounts.deny}</span>
            </div>
          </div>
          <div class="item-list" style="margin-top:10px;max-height:380px;overflow-y:auto;">
            ${
              audit.length
                ? [...audit]
                    .reverse()
                    .slice(0, 30)
                    .map(
                      (ev) => `
                <div class="ev-row">
                  <div class="ev-row-head">
                    <span class="mono"><strong>${escapeHtml(ev.decision || ev.action || "audit")}</strong> · ${escapeHtml(ev.actor || "agent")}</span>
                    <span class="muted-xs mono">${escapeHtml(ev.op || ev.kind || "")}</span>
                  </div>
                  <div class="ev-payload">${escapeHtml(ev.target || ev.path || ev.reason || JSON.stringify(ev).slice(0, 120))}</div>
                </div>`,
                    )
                    .join("")
                : `<div class="muted-xs">No security audit events logged yet.</div>`
            }
          </div>
        </article>
      </div>
    `;
  }

  function renderSettingsSummaryHtml() {
    const pol = (lastPayload || state.guardrailsData)?.policy || {};
    const mode = String(pol.default_file_mode || pol.default_mode || "rw").toUpperCase();
    const rulesCount = Array.isArray(pol.rules) ? pol.rules.length : 0;
    const denyTags = Array.isArray(pol.deny_tags) ? pol.deny_tags : ["secret", "private"];
    const counts = computeWebMCPPolicyCounts(getWebMCPTools(), pol);
    const gateLabel = counts.evaluatedByServer ? "WebMCP Policy Rules" : "Declared Tool Risks";
    return `
      <div class="subcard" style="margin-top:12px;">
        <div class="subcard-title">
          <span>Layer 1 Guardrails &amp; WebMCP Policy</span>
          <span class="pill pill-mono">default: ${escapeHtml(mode)}</span>
        </div>
        <div class="slot-grid">
          <div class="kv-mini"><div class="kv-mini-label">Custom Rules / Deny Tags</div><div class="kv-mini-val">${rulesCount} rules · ${denyTags.length} deny tags</div></div>
          <div class="kv-mini"><div class="kv-mini-label">${escapeHtml(gateLabel)}</div><div class="kv-mini-val">auto ${counts.auto} · confirm ${counts.confirm} · deny ${counts.deny}</div></div>
        </div>
        <div class="popover-row" style="margin-top:8px;">
          <button type="button" id="btn-settings-open-guardrails" class="btn btn-secondary btn-sm">Open Guardrails &amp; Audit</button>
        </div>
      </div>
    `;
  }

  function wire() {
    $("btn-guardrails-refresh")?.addEventListener("click", () => refresh());
    $("guardrails-door-body")?.addEventListener("click", (ev) => {
      const modeBtn = ev.target.closest("[data-gr-mode]");
      if (modeBtn && lastPayload?.policy) {
        const next = buildUpdatedGuardrailPolicy(lastPayload.policy, { defaultMode: modeBtn.dataset.grMode });
        savePolicy(next, `Guardrails default mode → ${modeBtn.dataset.grMode}`);
        return;
      }
      const showBtn = ev.target.closest("[data-gr-show], [data-gr-show-all]");
      if (showBtn) {
        showBtn.disabled = true;
        const one = showBtn.dataset.grShow;
        api.showHiddenFiles(one ? [one] : (lastPayload || state.guardrailsData).found.followed.map((f) => f.path)).then(refresh, (err) => {
          showBtn.disabled = false;
          showToast(err.message, true);
        });
        return;
      }
      const delBtn = ev.target.closest("[data-gr-del-rule]");
      if (delBtn && lastPayload?.policy) {
        const idx = Number(delBtn.dataset.grDelRule);
        const next = buildUpdatedGuardrailPolicy(lastPayload.policy, { removeRuleIndex: idx });
        savePolicy(next, "Removed guardrail rule");
      }
    });
    $("guardrails-door-body")?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      if (!lastPayload?.policy) return;
      if (ev.target.id === "gr-add-rule-form") {
        const glob = $("gr-rule-glob")?.value || "";
        const mode = $("gr-rule-mode")?.value || "deny";
        if (!glob.trim()) return;
        const next = buildUpdatedGuardrailPolicy(lastPayload.policy, { addRule: { glob, mode } });
        savePolicy(next, `Added ${mode} rule for ${glob.trim()}`);
      } else if (ev.target.id === "gr-add-tag-form") {
        const tag = $("gr-deny-tag-input")?.value || "";
        if (!tag.trim()) return;
        const next = buildUpdatedGuardrailPolicy(lastPayload.policy, { addDenyTag: tag });
        savePolicy(next, `Added deny tag #${tag.trim()}`);
      }
    });
  }

  return { refresh, renderDoor, renderSettingsSummaryHtml, wire };
}

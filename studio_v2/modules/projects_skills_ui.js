/**
 * KVDeck Studio v2 — Wave E.2 Per-Project Rules vs Skills / Seam Packs Token Budget UI
 */
import { api } from "./api_client.js";
import { escapeHtml, fmtNum } from "./utils.js";

/** Pure helper: compute Rules vs Skills token budget bar percentages. */
export function computeProjectBudgetBars(budget = {}) {
  const rulesTok = Math.max(0, Number(budget.rules_tokens || 0));
  const skillsLoaded = Math.max(0, Number(budget.skills_loaded_tokens || 0));
  const skillsTotal = Math.max(0, Number(budget.skills_total_tokens || 0));
  const saved = Math.max(0, Number(budget.t0_savings_tokens ?? skillsTotal - skillsLoaded));
  const denom = Math.max(1, rulesTok + skillsTotal);
  return {
    rulesPct: Math.round((rulesTok / denom) * 100),
    loadedSkillsPct: Math.round((skillsLoaded / denom) * 100),
    savedPct: Math.round((saved / denom) * 100),
    rulesTok,
    skillsTotal,
    skillsLoaded,
    saved,
  };
}

export function createProjectsSkillsUiController() {
  let skillQuery = "";
  let customizations = null;

  async function renderProjectsTab(host) {
    if (!host) return;
    if (!customizations) {
      host.innerHTML = `<div class="muted-xs" style="padding:10px;">Scanning workspace rules &amp; SKILL.md packs…</div>`;
      customizations = await api.getProjectCustomizations().catch(() => null);
    }
    const data = customizations || { budget: {}, rules: [], skills: [], projects: [] };
    const bars = computeProjectBudgetBars(data.budget);
    const q = skillQuery.trim().toLowerCase();
    const filteredSkills = (data.skills || []).filter(
      (s) => !q || String(s.name).toLowerCase().includes(q) || String(s.description || "").toLowerCase().includes(q),
    );
    host.innerHTML = `
      <div class="subcard">
        <div class="subcard-title">
          <span>Workspace Projects</span>
          <button type="button" id="proj-refresh-btn" class="btn btn-ghost btn-xs">Rescan</button>
        </div>
        ${(data.projects || [])
          .map(
            (p) => `<div class="setting-row">
              <div><div class="setting-row-title">${escapeHtml(p.name)}</div>
              <div class="setting-row-desc mono">${p.rules_count} rules · ${p.skills_count} project skills</div></div>
              <span class="pill pill-emerald">Active</span>
            </div>`,
          )
          .join("")}
      </div>

      <div class="subcard">
        <div class="subcard-title">
          <span>Rules vs Skills / Seam Packs Token Budget</span>
          <span class="pill pill-emerald">T0 Savings: ${fmtNum(bars.saved)} tok (${data.budget?.t0_savings_pct ?? 0}%)</span>
        </div>
        <div class="tok-budget-bar" aria-label="Token budget breakdown">
          <div class="tok-bar-rules" style="width:${bars.rulesPct}%" title="Rules: ${bars.rulesTok} tok"></div>
          <div class="tok-bar-skills" style="width:${bars.loadedSkillsPct}%" title="Loaded Skills: ${bars.skillsLoaded} tok"></div>
          <div class="tok-bar-saved" style="width:${bars.savedPct}%" title="Lazy T0 Saved: ${bars.saved} tok"></div>
        </div>
        <div class="muted-xs mono" style="margin-top:6px;">Rules: ${fmtNum(bars.rulesTok)} tok · Active Skills: ${fmtNum(bars.skillsLoaded)} tok · Lazy Pool: ${fmtNum(bars.skillsTotal)} tok</div>
      </div>

      <div class="subcard">
        <div class="subcard-title"><span>Browsable Skills &amp; Seam Packs (SKILL.md)</span><span class="pill pill-mono">${filteredSkills.length}</span></div>
        <input id="proj-skill-search" type="search" class="input input-sm" value="${escapeHtml(skillQuery)}" placeholder="Filter Global / Project skills…" />
        <div class="or-catalog-list">
          ${filteredSkills
            .map(
              (s) => `<div class="or-model-row">
                <div class="or-model-meta">
                  <div class="or-model-name">${escapeHtml(s.name)}</div>
                  <div class="skill-desc-clamp" title="${escapeHtml(s.description || "")}">${escapeHtml(s.description || "")}</div>
                </div>
                <div class="or-model-acts">
                  <span class="pill ${s.scope === "Project" ? "pill-emerald" : "pill-mono"}">${escapeHtml(s.scope)}</span>
                  <span class="pill pill-mono">~${fmtNum(s.est_tokens)}t</span>
                </div>
              </div>`,
            )
            .join("") || `<div class="muted-xs" style="padding:8px;">No matching skills found.</div>`}
        </div>
      </div>`;

    host.querySelector("#proj-refresh-btn")?.addEventListener("click", async () => {
      customizations = await api.getProjectCustomizations().catch(() => null);
      renderProjectsTab(host);
    });
    host.querySelector("#proj-skill-search")?.addEventListener("input", (e) => {
      skillQuery = e.target.value;
      renderProjectsTab(host);
    });
  }

  return { renderProjectsTab };
}

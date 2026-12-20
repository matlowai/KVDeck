/**
 * KVDeck Studio v2 — 60-Second .kvcore/ Setup Wizard, SHY Sleep & 75% Context Wrap & Reflect Banner
 */
import { api } from "./api_client.js";
import { escapeHtml, shortHash, showToast } from "./utils.js";

/** Pure helper: parse compact character lines (`Name | Role | visibility`) for 60s Setup Wizard. */
export function parseCastLinesForWizard(rawText) {
  return String(rawText || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((line) => {
      const parts = line.split("|").map((p) => p.trim());
      return {
        name: parts[0] || "Companion",
        role: parts[1] || "companion",
        epistemic_visibility: parts[2] || "public",
        notes: parts[3] || "",
      };
    });
}

/**
 * Pure helper: evaluate calm 75% Context Wrap & Reflect hairline banner.
 * Appears ONLY when context occupancy crosses >= 75%.
 */
export function evaluateContextWrapBanner({ usedTokens = 0, contextLimit = 262144 } = {}) {
  const limit = Math.max(1, Number(contextLimit) || 262144);
  const used = Math.max(0, Number(usedTokens) || 0);
  const pct = Math.round((used / limit) * 100);
  const show = pct >= 75;
  return {
    show,
    pct,
    usedTokens: used,
    contextLimit: limit,
    message: show
      ? `Context at ${pct}% (${used.toLocaleString()} / ${limit.toLocaleString()} tok) — Wrap & Reflect keeps hot .kvb bricks in VRAM.`
      : "",
  };
}

export function createKvCoreWizardController({ state, onRefreshCore, onRefreshLight } = {}) {
  const $ = (id) => document.getElementById(id);
  let open = false;

  function setOpen(next) {
    open = Boolean(next);
    const bd = $("kvcore-wizard-backdrop");
    if (!bd) return;
    bd.classList.toggle("is-hidden", !open);
    bd.setAttribute("aria-hidden", String(!open));
    if (open) $("v2-wiz-name")?.focus();
  }

  function updateContextWrapBanner() {
    const banner = $("context-wrap-banner");
    if (!banner) return;
    const used = Number(state.studioState?.busSlotRibbon?.total_tokens || 0);
    const limit = Number(
      state.topology?.brain?.active?.context_window ||
        state.capabilities?.limits?.context_tokens ||
        262144,
    );
    const info = evaluateContextWrapBanner({ usedTokens: used, contextLimit: limit });
    banner.classList.toggle("is-hidden", !info.show);
    if (info.show) {
      const msgEl = $("context-wrap-msg");
      if (msgEl) msgEl.textContent = info.message;
    }
  }

  async function runShySleep() {
    try {
      const res = await api.runSleepConsolidate({});
      showToast(`SHY Sleep Consolidation complete (decayed=${res.decayed_bricks ?? 0})`);
      await onRefreshCore?.();
      await onRefreshLight?.();
    } catch (err) {
      showToast(`SHY Sleep failed: ${err.message}`, true);
    }
  }

  function wire() {
    $("btn-open-kvcore-wizard")?.addEventListener("click", () => setOpen(true));
    $("btn-kvcore-wizard-close")?.addEventListener("click", () => setOpen(false));
    $("btn-kvcore-wizard-cancel")?.addEventListener("click", () => setOpen(false));
    $("kvcore-wizard-backdrop")?.addEventListener("click", (ev) => {
      if (ev.target.id === "kvcore-wizard-backdrop") setOpen(false);
    });
    $("btn-memory-shy-sleep")?.addEventListener("click", () => runShySleep());
    $("btn-context-wrap-reflect")?.addEventListener("click", () => runShySleep());
    $("btn-context-wrap-dismiss")?.addEventListener("click", () => {
      $("context-wrap-banner")?.classList.add("is-hidden");
    });

    $("v2-kvcore-wizard-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const status = $("v2-wiz-status");
      if (status) status.textContent = "Compiling 4-layer .kvcore/ cartridge…";
      try {
        const answers = {
          persona_name: $("v2-wiz-name")?.value || "KVDeck Companion",
          persona_description: $("v2-wiz-desc")?.value || "",
          tone: $("v2-wiz-tone")?.value || "warm",
          voice_pack: $("v2-wiz-voice")?.value || "hero",
          memory_rules: $("v2-wiz-rules")?.value || "",
          characters: parseCastLinesForWizard($("v2-wiz-cast")?.value || ""),
        };
        const res = await api.compileKvCoreWizard({
          answers,
          apply_to_active: true,
          save: Boolean($("v2-wiz-save")?.checked),
        });
        showToast(`Compiled .kvcore/ "${res.layers?.["01_soul"]?.name || res.core_id}" (${shortHash(res.core_sha256)})`);
        setOpen(false);
        await onRefreshCore?.();
        await onRefreshLight?.();
      } catch (err) {
        if (status) status.textContent = `Error: ${err.message}`;
        showToast(`Wizard failed: ${err.message}`, true);
      }
    });
  }

  return {
    open: () => setOpen(true),
    close: () => setOpen(false),
    updateContextWrapBanner,
    runShySleep,
    wire,
  };
}

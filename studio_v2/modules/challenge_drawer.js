/**
 * KVDeck Studio v2 — Calm Right Slide-Over Blind Challenge Drawer
 *
 * Launches 1-Click Blind CrossCheck (B4/B9) with `writer_think_stripped = true`
 * AND $0.00 4-Role Steering Council verdicts (Go / Hold / Pivot).
 */
import { api } from "./api_client.js";
import { stripThinkBlocksForSpeech } from "./a11y_voice.js";
import { escapeHtml, showToast } from "./utils.js";

export const VALID_CHALLENGE_MODE_PACKS = new Set(["4-core", "16-full"]);

/**
 * Enforce strict blind review invariant:
 * NEVER leak writer `<think>` tokens into the reviewer challenge payload,
 * and always send a canonical `reflection_engine.py` mode_pack (`4-core` | `16-full`).
 */
export function buildBlindChallengePayload(turnOrText, { modePack = "4-core", evidence = "" } = {}) {
  const raw = typeof turnOrText === "string" ? turnOrText : String(turnOrText?.content || "");
  const cleanDecision = stripThinkBlocksForSpeech(raw);
  const normPack = VALID_CHALLENGE_MODE_PACKS.has(String(modePack || "").toLowerCase())
    ? String(modePack).toLowerCase()
    : "4-core";
  return {
    decision: cleanDecision || "Evaluate latest assistant response.",
    evidence: stripThinkBlocksForSpeech(evidence),
    mode_pack: normPack,
    wave_size: normPack === "16-full" ? 8 : 4,
    metadata: {
      writer_think_stripped: true,
      source: "studio_v2_challenge_drawer",
    },
  };
}

export function extractChallengePrompts(batch = null) {
  if (!batch || typeof batch !== "object") return [];
  if (Array.isArray(batch.prompts) && batch.prompts.length) return batch.prompts;
  if (Array.isArray(batch.waves)) {
    const out = [];
    for (const w of batch.waves) {
      if (Array.isArray(w?.prompts)) out.push(...w.prompts);
      else if (Array.isArray(w)) out.push(...w);
    }
    return out;
  }
  return Array.isArray(batch.tasks) ? batch.tasks : [];
}

export function createChallengeDrawerController({ state } = {}) {
  const $ = (id) => document.getElementById(id);
  let isOpen = false;
  let activeSubject = "";
  let lastBatch = null;
  let lastError = null;

  function setOpen(open) {
    isOpen = Boolean(open);
    const el = $("challenge-drawer");
    if (!el) return;
    el.classList.toggle("is-open", isOpen);
    el.setAttribute("aria-hidden", String(!isOpen));
  }

  function renderBody() {
    const body = $("challenge-drawer-body");
    if (!body) return;
    const statusBadge = lastError
      ? `Error · ${lastError}`
      : lastBatch?.verdict || lastBatch?.recommendation
        ? String(lastBatch.verdict || lastBatch.recommendation)
        : lastBatch
          ? "Prepared · awaiting review"
          : "Idle · not prepared";
    const prompts = extractChallengePrompts(lastBatch);
    const stripState = lastBatch
      ? `writer_think_stripped: ${String(Boolean(lastBatch.writer_think_stripped ?? lastBatch.metadata?.writer_think_stripped))}`
      : "Waiting for challenge batch";

    body.innerHTML = `
      <div class="subcard">
        <div class="subcard-title">
          <span>Blind Review Batch Builder</span>
          <span class="pill pill-mono">${escapeHtml(stripState)}</span>
        </div>
        <p class="muted-xs">Writer <code>&lt;think&gt;</code> blocks are stripped before preparing clean-KV reflection review briefs via <code>/api/studio/reflection/challenge</code>.</p>
        <textarea id="challenge-decision-input" class="textarea" rows="3" placeholder="Decision or assistant reply to challenge…">${escapeHtml(activeSubject)}</textarea>
        <div class="popover-row" style="margin-top:8px;">
          <button type="button" id="btn-run-crosscheck" class="btn btn-primary btn-sm">Prepare 4-Core Review</button>
          <button type="button" id="btn-run-council" class="btn btn-secondary btn-sm">Prepare 16-Mode Review</button>
        </div>
      </div>

      <div class="subcard" style="margin-top:10px;">
        <div class="subcard-title">
          <span>Review Batch Status</span>
          <span class="pill pill-amber">${escapeHtml(statusBadge)}</span>
        </div>
        <div class="item-list">
          ${
            prompts.length
              ? prompts
                  .slice(0, 16)
                  .map(
                    (p, i) => `
              <div class="ev-row">
                <div class="ev-row-head">
                  <span class="mono"><strong>${escapeHtml(p.mode_id || p.title || p.mode || `Reviewer ${i + 1}`)}</strong></span>
                  <span class="pill pill-mono">${escapeHtml(p.verdict || "awaiting_review")}</span>
                </div>
                <div class="ev-payload">${escapeHtml(p.user_prompt || p.prompt || p.summary || JSON.stringify(p).slice(0, 160))}</div>
              </div>`,
                  )
                  .join("")
              : `<div class="muted-xs">${lastError ? escapeHtml(`Challenge request failed: ${lastError}`) : "No review prompts prepared yet. Click Prepare 4-Core Review or Prepare 16-Mode Review."}</div>`
          }
        </div>
      </div>
    `;
  }

  async function runChallenge(modePack = "4-core") {
    const decision = $("challenge-decision-input")?.value || activeSubject;
    const payload = buildBlindChallengePayload(decision, { modePack });
    lastError = null;
    try {
      const res = await api.runReflectionChallenge(payload);
      if (!res || res.ok === false) {
        throw new Error(res?.error || "Challenge batch rejected");
      }
      lastBatch = res;
      renderBody();
      const count = extractChallengePrompts(res).length;
      showToast(`Prepared ${payload.mode_pack} review batch (${count} prompts) · awaiting review`);
    } catch (err) {
      lastBatch = null;
      lastError = err.message;
      renderBody();
      showToast(`Challenge failed: ${err.message}`, true);
    }
  }

  function openForTurn(turn, mode = "4-core") {
    const raw = typeof turn === "string" ? turn : String(turn?.content || "");
    activeSubject = stripThinkBlocksForSpeech(raw).slice(0, 1200);
    lastBatch = null;
    lastError = null;
    setOpen(true);
    renderBody();
    if (activeSubject) {
      const pack = mode === "16-full" || mode === "council" ? "16-full" : "4-core";
      runChallenge(pack);
    }
  }

  function wire() {
    $("btn-challenge-close")?.addEventListener("click", () => setOpen(false));
    $("challenge-drawer-body")?.addEventListener("click", (ev) => {
      if (ev.target.id === "btn-run-crosscheck") runChallenge("4-core");
      else if (ev.target.id === "btn-run-council") runChallenge("16-full");
    });
    document.addEventListener("kvdeck:open_challenge", (ev) => {
      const prompt = ev.detail?.prompt || state.chatTurns[state.chatTurns.length - 1]?.content || "";
      openForTurn(prompt, ev.detail?.mode || "4-core");
    });
  }

  return { openForTurn, close: () => setOpen(false), isOpen: () => isOpen, wire };
}

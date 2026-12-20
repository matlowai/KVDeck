/**
 * KVDeck Studio v2 — Calm Right Slide-Over Blind Challenge Drawer
 *
 * Launches 1-Click Blind CrossCheck (B4/B9) with `writer_think_stripped = true`
 * AND $0.00 4-Role Steering Council verdicts (Go / Hold / Pivot).
 */
import { api } from "./api_client.js";
import { stripThinkBlocksForSpeech } from "./a11y_voice.js";
import { escapeHtml, showToast } from "./utils.js";

/**
 * Enforce strict CrossCheck (B4/B9) blind invariant:
 * NEVER leak writer `<think>` tokens into the reviewer challenge payload.
 */
export function buildBlindChallengePayload(turnOrText, { modePack = "crosscheck_b4_b9", evidence = "" } = {}) {
  const raw = typeof turnOrText === "string" ? turnOrText : String(turnOrText?.content || "");
  const cleanDecision = stripThinkBlocksForSpeech(raw);
  return {
    decision: cleanDecision || "Evaluate latest assistant response.",
    evidence: stripThinkBlocksForSpeech(evidence),
    mode_pack: modePack,
    wave_size: 4,
    metadata: {
      writer_think_stripped: true,
      source: "studio_v2_challenge_drawer",
    },
  };
}

const COUNCIL_ROLES = [
  { role: "Falsifier-QA", focus: "Edge cases, silent caps, regressions & invariant checks" },
  { role: "First-Principles-Analogist", focus: "KV cache physics & clean-room structural soundness" },
  { role: "Product-Taste-Honesty", focus: "Calm UX clarity & honest latency/capability reporting" },
  { role: "Tempo-Conductor", focus: "Minimal reversible next step & scope discipline" },
];

export function createChallengeDrawerController({ state } = {}) {
  const $ = (id) => document.getElementById(id);
  let isOpen = false;
  let activeSubject = "";
  let lastBatch = null;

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
    const verdict = lastBatch?.verdict || lastBatch?.recommendation || (lastBatch ? "Go (Blind CrossCheck Prepared)" : "Ready");
    const tasks = Array.isArray(lastBatch?.tasks) ? lastBatch.tasks : Array.isArray(lastBatch?.waves?.[0]) ? lastBatch.waves[0] : [];

    body.innerHTML = `
      <div class="subcard">
        <div class="subcard-title">
          <span>Blind Isolation Guarantee</span>
          <span class="pill pill-emerald mono">writer_think_stripped: true</span>
        </div>
        <p class="muted-xs">Writer <code>&lt;think&gt;</code> tokens are strictly stripped before clean-KV reviewers or the $0.00 4-Role Steering Council audit this decision.</p>
        <textarea id="challenge-decision-input" class="textarea" rows="3" placeholder="Decision or assistant reply to challenge…">${escapeHtml(activeSubject)}</textarea>
        <div class="popover-row" style="margin-top:8px;">
          <button type="button" id="btn-run-crosscheck" class="btn btn-primary btn-sm">Run Blind CrossCheck (B4/B9)</button>
          <button type="button" id="btn-run-council" class="btn btn-secondary btn-sm">$0.00 4-Role Council</button>
        </div>
      </div>

      <div class="subcard" style="margin-top:10px;">
        <div class="subcard-title">
          <span>Council / Reviewer Verdict</span>
          <span class="pill pill-amber">${escapeHtml(verdict)}</span>
        </div>
        <div class="item-list">
          ${
            tasks.length
              ? tasks
                  .slice(0, 8)
                  .map(
                    (t, i) => `
              <div class="ev-row">
                <div class="ev-row-head">
                  <span class="mono"><strong>${escapeHtml(t.mode || t.role || `Reviewer ${i + 1}`)}</strong></span>
                  <span class="pill pill-mono">${escapeHtml(t.verdict || "isolated_kv")}</span>
                </div>
                <div class="ev-payload">${escapeHtml(t.prompt || t.focus || t.summary || JSON.stringify(t).slice(0, 140))}</div>
              </div>`,
                  )
                  .join("")
              : COUNCIL_ROLES.map(
                  (r) => `
              <div class="ev-row">
                <div class="ev-row-head">
                  <span class="mono"><strong>${escapeHtml(r.role)}</strong></span>
                  <span class="pill pill-mono">Go / Hold / Pivot</span>
                </div>
                <div class="ev-payload">${escapeHtml(r.focus)}</div>
              </div>`,
                ).join("")
          }
        </div>
      </div>
    `;
  }

  async function runChallenge(modePack = "crosscheck_b4_b9") {
    const decision = $("challenge-decision-input")?.value || activeSubject;
    const payload = buildBlindChallengePayload(decision, { modePack });
    try {
      lastBatch = await api.runReflectionChallenge(payload);
      renderBody();
      showToast(`Blind ${modePack === "steering_council" ? "Steering Council" : "CrossCheck (B4/B9)"} prepared (writer_think_stripped=true)`);
    } catch (err) {
      showToast(`Challenge failed: ${err.message}`, true);
    }
  }

  function openForTurn(turn, mode = "crosscheck") {
    const raw = typeof turn === "string" ? turn : String(turn?.content || "");
    activeSubject = stripThinkBlocksForSpeech(raw).slice(0, 1200);
    lastBatch = null;
    setOpen(true);
    renderBody();
    if (activeSubject) {
      runChallenge(mode === "council" ? "steering_council" : "crosscheck_b4_b9");
    }
  }

  function wire() {
    $("btn-challenge-close")?.addEventListener("click", () => setOpen(false));
    $("challenge-drawer-body")?.addEventListener("click", (ev) => {
      if (ev.target.id === "btn-run-crosscheck") runChallenge("crosscheck_b4_b9");
      else if (ev.target.id === "btn-run-council") runChallenge("steering_council");
    });
    document.addEventListener("kvdeck:open_challenge", (ev) => {
      const prompt = ev.detail?.prompt || state.chatTurns[state.chatTurns.length - 1]?.content || "";
      openForTurn(prompt, ev.detail?.mode || "council");
    });
  }

  return { openForTurn, close: () => setOpen(false), isOpen: () => isOpen, wire };
}

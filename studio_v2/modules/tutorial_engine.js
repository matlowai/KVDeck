/**
 * KVDeck Studio v2 — Clean-Room Voiced Yellow-Orb Tutorial Engine
 *
 * Reuses all 26 `/assets/tutorial_vo/*.mp3` clips + `/assets/archmage_penguin_64.png`.
 * Supports Watch Me (Auto-Play) and Interactive (Your Turn), zero-disk-pollution staging,
 * Studio Helper Agent Q&A, mute toggle, and Recovery Hub.
 */
import { api } from "./api_client.js";
import {
  PENGUIN_AVATAR_URL,
  TUTORIAL_COMPLETE_AUDIO,
  V2_TUTORIALS,
  listAllTutorialAudioClips,
} from "./tutorial_scripts.js";
import { escapeHtml, showToast } from "./utils.js";

export { PENGUIN_AVATAR_URL, TUTORIAL_COMPLETE_AUDIO, V2_TUTORIALS, listAllTutorialAudioClips };

const MUTE_KEY = "kvdeck_v2_tutorial_muted";

export function createTutorialEngineController({ onSwitchDoor, onOpenWorkspace } = {}) {
  const $ = (id) => document.getElementById(id);
  let activeTut = null;
  let stepIdx = 0;
  let mode = "watch"; // "watch" | "interactive"
  let muted = false;
  let audioEl = null;
  let autoAdvanceTimer = null;
  let highlightedEls = [];

  try {
    muted = typeof localStorage !== "undefined" && localStorage.getItem(MUTE_KEY) === "1";
  } catch {
    muted = false;
  }

  function clearBeacons() {
    for (const el of highlightedEls) {
      el.classList.remove("v2-tut-glow");
    }
    highlightedEls = [];
    const orb = $("v2-tut-orb");
    if (orb) orb.classList.add("is-hidden");
  }

  function stopAudio() {
    if (autoAdvanceTimer) {
      clearTimeout(autoAdvanceTimer);
      autoAdvanceTimer = null;
    }
    if (audioEl) {
      try {
        audioEl.pause();
        audioEl.currentTime = 0;
      } catch {
        // ignore
      }
      audioEl = null;
    }
  }

  function glowTargets(targets = [], { note = "" } = {}) {
    clearBeacons();
    const lit = [];
    const list = Array.isArray(targets) ? targets : [targets];
    for (const t of list) {
      const el = document.querySelector(`[data-target="${t}"]`);
      if (el) {
        el.classList.add("v2-tut-glow");
        highlightedEls.push(el);
        lit.push(t);
      }
    }
    const first = highlightedEls[0];
    first?.closest?.(".sidebar-more-flyout")?.classList.remove("is-hidden"); // what is shown must be in sight
    const orb = $("v2-tut-orb");
    if (first && orb && typeof first.getBoundingClientRect === "function") {
      const rect = first.getBoundingClientRect();
      orb.style.left = `${Math.max(12, Math.min(window.innerWidth - 44, rect.left + rect.width / 2 - 14))}px`;
      orb.style.top = `${Math.max(12, Math.min(window.innerHeight - 44, rect.top - 10))}px`;
      orb.classList.remove("is-hidden");
    }
    if (note) showToast(note);
    return lit;
  }

  function playClip(src, onEnded) {
    stopAudio();
    if (muted || typeof Audio === "undefined") {
      if (mode === "watch" && onEnded) {
        autoAdvanceTimer = setTimeout(onEnded, 3200);
      }
      return;
    }
    try {
      audioEl = new Audio(src);
      audioEl.onended = () => {
        if (mode === "watch" && onEnded) {
          autoAdvanceTimer = setTimeout(onEnded, 600);
        }
      };
      audioEl.onerror = () => {
        if (mode === "watch" && onEnded) {
          autoAdvanceTimer = setTimeout(onEnded, 2600);
        }
      };
      audioEl.play().catch(() => {
        if (mode === "watch" && onEnded) {
          autoAdvanceTimer = setTimeout(onEnded, 2600);
        }
      });
    } catch {
      if (mode === "watch" && onEnded) {
        autoAdvanceTimer = setTimeout(onEnded, 2600);
      }
    }
  }

  function renderHud() {
    const hud = $("v2-tutorial-hud");
    if (!hud) return;
    if (!activeTut) {
      hud.classList.add("is-hidden");
      clearBeacons();
      return;
    }
    const step = activeTut.steps[stepIdx];
    hud.classList.remove("is-hidden");
    if (step.door) onSwitchDoor?.(step.door);
    glowTargets([step.target]);

    hud.innerHTML = `
      <div class="tut-hud-head">
        <div class="tut-hud-brand">
          <img src="${PENGUIN_AVATAR_URL}" alt="Archmage Penguin Guide" width="28" height="28" style="border-radius:50%;" />
          <div>
            <div class="tut-hud-title">${escapeHtml(activeTut.title)}</div>
            <div class="muted-xs mono">Step ${stepIdx + 1}/${activeTut.steps.length} · ${mode === "watch" ? "Watch Me" : "Interactive"}</div>
          </div>
        </div>
        <div class="popover-row">
          <button type="button" id="btn-tut-mute" class="btn btn-ghost btn-xs">${muted ? "Unmute" : "Mute"}</button>
          <button type="button" id="btn-tut-close" class="btn btn-ghost btn-xs">Exit</button>
        </div>
      </div>
      <div class="tut-hud-body">
        <div class="tut-step-title">${escapeHtml(step.title)}</div>
        <p class="tut-step-text">${escapeHtml(step.body)}</p>
      </div>
      <div class="tut-hud-actions">
        <button type="button" id="btn-tut-prev" class="btn btn-ghost btn-xs"${stepIdx === 0 ? " disabled" : ""}>Back</button>
        <button type="button" id="btn-tut-mode" class="btn btn-secondary btn-xs">${mode === "watch" ? "Switch to Interactive" : "Switch to Watch Me"}</button>
        <button type="button" id="btn-tut-next" class="btn btn-primary btn-xs">${stepIdx + 1 >= activeTut.steps.length ? "Finish" : "Next"}</button>
      </div>
      <form id="tut-helper-form" class="tut-helper-row">
        <input id="tut-helper-input" class="input" placeholder="Ask Studio Helper Agent about this step…" />
        <button type="submit" class="btn btn-secondary btn-xs">Ask</button>
      </form>
      <div id="tut-helper-reply" class="muted-xs"></div>
    `;

    playClip(step.audio, () => {
      if (activeTut && stepIdx + 1 < activeTut.steps.length) {
        stepIdx += 1;
        renderHud();
      }
    });
  }

  async function start(tutorialId, { runMode = "watch" } = {}) {
    const tut = V2_TUTORIALS.find((t) => t.id === tutorialId) || V2_TUTORIALS[0];
    if (!tut) return;
    activeTut = tut;
    stepIdx = 0;
    mode = runMode === "interactive" ? "interactive" : "watch";
    if (tut.scene) {
      api.stageTutorialScene(tut.scene).catch(() => {});
    }
    renderHud();
  }

  async function stop({ restore = true } = {}) {
    stopAudio();
    clearBeacons();
    activeTut = null;
    stepIdx = 0;
    const hud = $("v2-tutorial-hud");
    if (hud) hud.classList.add("is-hidden");
    if (restore) {
      await api.stageTutorialScene("clear").catch(() => {});
    }
  }

  function finish() {
    playClip(TUTORIAL_COMPLETE_AUDIO, null);
    showToast(`Tutorial complete: ${activeTut?.title || "KVDeck"}`);
    stop({ restore: true }).catch(() => {});
  }

  function renderHubHtml() {
    return `
      <div class="subcard" style="margin-top:12px;">
        <div class="subcard-title">
          <span>Guided Voiced Tutorials (5 Penguin Tours · 26 Audio Clips)</span>
          <button type="button" id="btn-tut-recover" class="btn btn-ghost btn-xs">Recovery Hub (Restore)</button>
        </div>
        <div class="item-list">
          ${V2_TUTORIALS.map(
            (t) => `
            <div class="fact-row">
              <div>
                <div class="fact-key">${escapeHtml(t.title)}</div>
                <div class="muted-xs">${escapeHtml(t.summary)}</div>
              </div>
              <div class="popover-row">
                <button type="button" class="btn btn-primary btn-xs" data-tut-start="${escapeHtml(t.id)}" data-tut-mode="watch">Watch Me</button>
                <button type="button" class="btn btn-secondary btn-xs" data-tut-start="${escapeHtml(t.id)}" data-tut-mode="interactive">Interactive</button>
              </div>
            </div>`,
          ).join("")}
        </div>
      </div>
    `;
  }

  function wire() {
    $("v2-tutorial-hud")?.addEventListener("click", (ev) => {
      if (ev.target.id === "btn-tut-close") {
        stop({ restore: true });
      } else if (ev.target.id === "btn-tut-mute") {
        muted = !muted;
        try {
          localStorage.setItem(MUTE_KEY, muted ? "1" : "0");
        } catch {
          // ignore
        }
        if (muted) stopAudio();
        renderHud();
      } else if (ev.target.id === "btn-tut-prev" && stepIdx > 0) {
        stepIdx -= 1;
        renderHud();
      } else if (ev.target.id === "btn-tut-next") {
        if (activeTut && stepIdx + 1 < activeTut.steps.length) {
          stepIdx += 1;
          renderHud();
        } else {
          finish();
        }
      } else if (ev.target.id === "btn-tut-mode") {
        mode = mode === "watch" ? "interactive" : "watch";
        renderHud();
      }
    });

    $("v2-tutorial-hud")?.addEventListener("submit", async (ev) => {
      if (ev.target.id !== "tut-helper-form") return;
      ev.preventDefault();
      const q = $("tut-helper-input")?.value?.trim();
      const out = $("tut-helper-reply");
      if (!q || !out) return;
      out.textContent = "Asking Studio Helper Agent…";
      try {
        const res = await api.askTutorialHelper(q, {
          tutorialContext: activeTut ? { id: activeTut.id, step: stepIdx } : null,
          useLlm: false,
        });
        out.textContent = res.answer || res.message || "Helper ready.";
        if (Array.isArray(res.actions)) {
          for (const act of res.actions) {
            if (act.type === "glow" && act.targets) glowTargets(act.targets);
            if (act.type === "workspace" && act.workspace) onOpenWorkspace?.(act.workspace);
          }
        }
      } catch (err) {
        out.textContent = `Helper error: ${err.message}`;
      }
    });
  }

  const ctrl = {
    start,
    stop,
    glow: glowTargets,
    renderHubHtml,
    wire,
    getState: () => ({
      activeId: activeTut?.id || null,
      stepIdx,
      mode,
      muted,
    }),
  };
  if (typeof window !== "undefined") window.KVDeckV2Tutorials = ctrl;
  return ctrl;
}

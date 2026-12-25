/**
 * Where a request belongs: before it is sent, the server asks the model in one word (kvlink/studio/first_place.py), and the page goes there.
 *
 * What the person has chosen by hand counts more: in that conversation nobody is asked any more. The same holds for the layout and the
 * side pane, so that a pane that was closed does not come back with the next request.
 */
import { LAYOUT_MODE_KEY } from "./layout_modes.js";
import { escapeHtml } from "./utils.js";

export const CHAT = "chat";
export const AGENT = "coding_agent";
export const KEPT_KEY = "kvdeck_v2_place_by_hand";

/** Is there anything to choose? With a connected model, or without tools, the coding agent cannot or must not take the request. */
export const canChoose = ({ cloud, tools, hand }) => !cloud && tools && !hand;

/** The line above the box. `at`: {place, kind}; kind: "moved", "back", "wish" (it would belong there, but cannot go), "slow". */
export function placeLineHtml(at, { running = false, files = 0 } = {}) {
  const button = (what, label) => `<button type="button" class="btn btn-secondary btn-xs" data-place="${what}">${escapeHtml(label)}</button>`;
  const row = (text, ...buttons) => `<div class="agents-line-row"><span>${escapeHtml(text)}</span>${buttons.join("")}</div>`;
  if (at?.kind === "moved") {
    const show = button("files", files ? `Changes (${files})` : "Changes");
    return row("Working as coding agent in this folder.", show, button("chat", running ? "Just answer here instead" : "Back to the chat"));
  }
  if (at?.kind === "back") return row("This one is answered in the chat. Nothing is changed in the folder.", button("agent", "Let the coding agent do it"));
  if (at?.kind === "wish") return row("This sounds like work in the folder. The coding agent does not work in an incognito chat.");
  if (at?.kind === "slow") return row("This model takes too long to choose the right place first, so it is not asked any more. The button Coding Agent is under + beside the box.");
  return "";
}

/**
 * `ask(body)`: the server's answer {place, why}. `cloud()`: the name of a connected model that answers here, or "". `setAgent(on)`, `setLayout(mode)`:
 * change the page. `files`: the pane beside the conversation (`agent_files.js`). `again(agent)`: end the running answer and ask the same there.
 */
export function createFirstPlace({
  state, ask, cloud, setAgent, setLayout, files, again, isPhone = () => false, doc = globalThis.document, store = globalThis.localStorage,
}) {
  const el = doc.getElementById("place-line");
  const byHand = readKept(); // conversation -> place, also after a reload
  const known = new Map(); // conversation -> {place, kind, layoutByHand, paneByHand}
  let open = null;
  let ownLayout = ""; // the person's, while the page has changed it by itself

  function readKept() {
    try {
      return new Map(Object.entries(JSON.parse(store?.getItem(KEPT_KEY) || "{}")));
    } catch {
      return new Map();
    }
  }
  function keep() {
    const there = new Set((state.studioState?.threads || []).map((t) => t.id));
    for (const id of byHand.keys()) if (there.size && !there.has(id)) byHand.delete(id);
    try {
      store?.setItem(KEPT_KEY, JSON.stringify(Object.fromEntries(byHand)));
    } catch {
      // a page without storage forgets it with the reload
    }
  }

  const here = () => (state.privateDraft ? "" : state.studioState?.activeThreadId || "");
  function of(id) {
    if (!known.has(id)) known.set(id, { place: "", kind: "" });
    return known.get(id);
  }

  function toWork(at) {
    if (state.layoutMode === "engineering" || at.layoutByHand) return;
    ownLayout = state.layoutMode;
    setLayout("engineering");
    try {
      store?.setItem(LAYOUT_MODE_KEY, ownLayout); // the next visit begins as the person has set it
    } catch {
      // without storage nothing is kept anyway
    }
  }
  function layoutBack() {
    if (ownLayout) setLayout(ownLayout);
    ownLayout = "";
  }

  function render() {
    if (!el) return;
    const html = placeLineHtml(of(here()), { running: state.chatStreaming, files: files.count() });
    if (el.dataset.shown === html) return;
    el.dataset.shown = html;
    el.innerHTML = html;
    el.classList.toggle("is-hidden", !html);
  }

  /** Another conversation has been opened, or the coding agent went on in a new one by itself. */
  function sync() {
    const id = here();
    if (id !== open) {
      const before = open;
      open = id;
      if (before && state.chatStreaming) {
        known.set(id, of(before));
        if (byHand.has(before)) byHand.set(id, byHand.get(before));
      } else if (before !== null) {
        const hand = byHand.get(id);
        const was = of(before);
        if (hand) setAgent(hand === AGENT);
        else if (of(id).kind === "moved") setAgent(true);
        else if (was.kind === "moved") setAgent(false); // it was on for that conversation only
        if (of(id).kind === "moved") toWork(of(id));
        else layoutBack();
        files.clear();
        files.close();
      } else if (byHand.has(id)) setAgent(byHand.get(id) === AGENT); // the page was opened
    }
    render();
  }

  /** `chosen`: the person has pressed for it. */
  function goTo(place, kind, chosen = false) {
    const at = of(here());
    if (chosen) {
      byHand.set(here(), place);
      keep();
    }
    Object.assign(at, { place, kind });
    setAgent(place === AGENT);
    if (place === AGENT) {
      toWork(at);
      if (!at.paneByHand && !isPhone() && state.activeDoor === "chat") files.open();
    } else if (chosen) {
      files.close();
      layoutBack();
    }
    render();
  }

  /** Before a request goes out. `run`: the answer that has begun, so that Stop also ends this question. Never throws. */
  async function before(message, run) {
    const at = of(here());
    if (!canChoose({ cloud: cloud(), tools: state.enableToolsMode, hand: byHand.has(here()) })) return;
    const now = state.codingAgentMode ? AGENT : CHAT;
    const answerId = `place_${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
    run?.named(answerId);
    let said = {};
    try {
      said = await ask({ message, thread_id: here(), now, incognito: Boolean(state.ephemeralMode), answer_id: answerId }) || {};
    } catch {
      // the request goes on as it would have
    }
    run?.named("");
    if (byHand.has(here())) return; // pressed while the model was asked
    if (said.why === "too slow" && !at.told) Object.assign(at, { kind: "slow", told: true });
    else if (at.kind === "slow" || at.kind === "wish" || at.kind === "back") at.kind = "";
    if (state.ephemeralMode) {
      if (said.place === AGENT) at.kind = "wish";
    } else if (said.place === AGENT) goTo(AGENT, "moved");
    else if (said.place === CHAT && now === AGENT) goTo(CHAT, "back");
    render();
  }

  async function onPress(ev) {
    const what = ev.target.closest("[data-place]")?.dataset.place;
    if (what === "files") return files.open();
    if (what === "chat") {
      const running = state.chatStreaming;
      goTo(CHAT, "", true);
      if (running) await again();
    } else if (what === "agent") {
      goTo(AGENT, "moved", true);
      await again();
    }
  }

  /** What the person presses elsewhere on the page. The button itself has done its work when the press arrives here. */
  function onElsewhere(ev) {
    const hit = (css) => ev.target.closest?.(css);
    const at = of(here());
    if (hit("#btn-hairline-coding-agent")) {
      byHand.set(here(), state.codingAgentMode ? AGENT : CHAT);
      keep();
      Object.assign(at, { place: byHand.get(here()), kind: "" });
      render();
    } else if (hit("#btn-layout-knowledge, #btn-layout-engineering, [data-pick-layout]")) {
      at.layoutByHand = true;
      ownLayout = "";
    } else if (hit("#btn-split-close, #btn-chat-toggle-split, [data-close-split-tab]")) at.paneByHand = true;
  }

  function wire() {
    el?.addEventListener("click", onPress);
    doc.addEventListener("click", onElsewhere);
  }

  return { wire, sync, render, before };
}

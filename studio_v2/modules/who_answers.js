/**
 * Which model answers in a conversation: the local one, or a connected Claude, Gemini or OpenAI model.
 *
 * The page sends the choice that it shows with every question, so what stands at the box is what answers. The server keeps it with
 * the conversation, and with every answer who gave it.
 */
import { escapeHtml, fmtNum } from "./utils.js";

function threadOf(state) {
  const st = state.studioState;
  return st?.threads?.find((t) => t.id === st.activeThreadId) || null;
}

/** `provider:model`, or empty for the local model. A private draft has no conversation on the server, so the page keeps it. */
export function choiceOf(state) {
  return (state.privateDraft ? state.draftAnswerWith : threadOf(state)?.answer_with) || "";
}

const modelIn = (choice) => choice.slice(choice.indexOf(":") + 1);
const connected = (state) => state.cloudProviders?.answerers || [];

/** The cloud model that answers here; null for the local one. Without `address` it is chosen, but not connected (any more). */
export function chosenModel(state) {
  const choice = choiceOf(state);
  if (!choice) return null;
  return connected(state).find((a) => a.choice === choice)
    || { ...connected(state).find((a) => a.choice.split(":")[0] === choice.split(":")[0]), choice, model: modelIn(choice) };
}

export function modelLabel(state) {
  const choice = choiceOf(state);
  return choice && modelIn(choice);
}

const row = (choice, title, sub, active) => `
  <button type="button" class="backbone-row${active ? " is-active" : ""}" data-answer-with="${escapeHtml(choice)}" aria-pressed="${active}">
    <div class="backbone-row-main">
      <div class="backbone-row-title">${escapeHtml(title)}</div>
      <div class="backbone-row-sub">${escapeHtml(sub)}</div>
    </div>
    ${active ? `<span class="status-pill st-applied">Answers</span>` : ""}
  </button>`;

/** The first part of the menu at the model's name. */
export function whoSectionHtml(state, localModel) {
  const choice = choiceOf(state);
  const rows = [row("", "Local model", localModel, !choice)];
  const named = (a) => row(a.choice, [a.name, a.model].filter(Boolean).join(" · "), a.away ? "Text leaves this computer" : a.address || "Not connected", a.choice === choice);
  rows.push(...connected(state).map(named));
  const chosen = chosenModel(state);
  if (chosen && !connected(state).includes(chosen)) rows.push(named(chosen));
  return `
    <div class="popover-section">
      <div class="popover-label">Who answers in this conversation</div>
      <div class="backbone-list">${rows.join("")}</div>
      <button type="button" class="btn btn-ghost btn-xs" data-connect-cloud="1">Connect Claude, Gemini or OpenAI…</button>
    </div>`;
}

/** What leaves the computer: once for a project, until the person has read it. A note, not a question. */
export function noteHtml(state) {
  const a = chosenModel(state);
  if (!a?.away || state.studioState?.cloudTold) return "";
  return `
    <span>${escapeHtml(a.name)} answers here now. Your questions, this conversation, the loaded files and files that ${escapeHtml(a.name)} opens
    itself leave this computer and go to ${escapeHtml(a.address)}. Hidden files never go.</span>
    <div class="popover-row">
      <button type="button" class="btn btn-secondary btn-xs" data-cloud-told="1">Got it</button>
      <button type="button" class="btn btn-ghost btn-xs" data-answer-with="">Use the local model</button>
    </div>`;
}

/** Who gave an answer, and what it took. `mixed`: a cloud model answers here or has done so; else there is nothing to tell apart. */
export function answeredLine(turn, mixed) {
  const look = turn.receipt?.second_look;
  const r = (look?.shown ? look.receipt : turn.receipt) || {};
  const by = r.answered_by;
  if (!by) return mixed && turn.receipt ? ["Local model", r.model_id].filter(Boolean).join(" · ") : "";
  const parts = [by.name, by.model];
  if (by.usage) {
    const cached = by.usage.from_cache ? ` (${fmtNum(by.usage.from_cache)} from its cache)` : "";
    parts.push(`${fmtNum(by.usage.in)} tokens in${cached}, ${fmtNum(by.usage.out)} out`);
  }
  if (by.cut_off) parts.push("stops here: the longest answer this model gives");
  if (by.left_out?.length) parts.push(`too long to send: ${by.left_out.join(", ")}`);
  return parts.join(" · ");
}

export const isMixed = (state) => Boolean(choiceOf(state)) || state.chatTurns.some((t) => t.receipt?.answered_by || t.receipt?.second_look?.receipt?.answered_by || t.swipes?.some((s) => s.receipt?.answered_by));

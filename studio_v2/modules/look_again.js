/**
 * Look at it again: the model reads an answer, or a scene, once more and writes a second version. The first one always stays,
 * and the person can compare both and choose. See kvlink/studio/second_look.py for what is known about it.
 */
import { streamPostSse } from "./sdk_serializers.js";
import { escapeHtml } from "./utils.js";

const LOOK_TITLE = "The model reads this again, notes at most three weak places and writes a second version. The first one stays. Tried out with creative texts only.";
const STEPS = { 1: "reads it again", 2: "writes the second version" };

/** `progress(text)`: what happens now. `send`: for an editor, the way of the page that it stands in. Returns {ok, look, turn, nothing, stopped, error}. */
export async function lookAgain(body, { who, progress, signal, onNamed, send = (b, h) => streamPostSse("/api/studio/chat/look_again", b, h) }) {
  let end = {};
  let error = "";
  let words = 0;
  let step = 1;
  await send(body, {
    signal, onNamed,
    onEvent(name, payload) {
      if (name === "look") step = payload.step;
      else if (name === "content") words += (String(payload.delta).match(/\s\S/g) || []).length;
      else if (name === "error") error = payload.error || "Unknown error";
      else if (name === "done") end = payload;
      if (name === "look" || name === "content") progress(`${who} ${STEPS[step]}…${words ? ` ${words} words` : ""}`);
    },
  });
  return { ...end, error };
}

/** Both texts with the words marked that the other one does not have. Very long texts stay without marks. */
export function markedBoth(first, second) {
  const [a, b] = [first, second].map((t) => t.match(/\s+|[^\s]+/g) || []);
  let from = 0;
  while (from < a.length && from < b.length && a[from] === b[from]) from++;
  let end = 0;
  while (end < Math.min(a.length, b.length) - from && a.at(-1 - end) === b.at(-1 - end)) end++;
  const [m, n] = [a.length - end - from, b.length - end - from];
  if (m * n > 9e6) return [escapeHtml(first), escapeHtml(second)];
  const long = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1)); // the longest common rest from here on
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) long[i][j] = a[from + i] === b[from + j] ? long[i + 1][j + 1] + 1 : Math.max(long[i + 1][j], long[i][j + 1]);
  }
  const own = [new Set(), new Set()];
  for (let i = 0, j = 0; i < m || j < n;) {
    if (i < m && j < n && a[from + i] === b[from + j]) { i++; j++; }
    else if (j >= n || (i < m && long[i + 1][j] >= long[i][j + 1])) own[0].add(from + i++);
    else own[1].add(from + j++);
  }
  return [a, b].map((words, k) => words
    .map((w, i) => (own[k].has(i) && w.trim() ? `<mark>${escapeHtml(w)}</mark>` : escapeHtml(w)))
    .join("").replaceAll("</mark> <mark>", " "));
}

const NAMES = ["First version", "Second version"];

/** Both versions, side by side or one below the other. `shown`: the one in use, -1 if none is chosen yet. */
export function bothHtml({ texts, notes }, shown, attrs = "") {
  const marked = markedBoth(...texts);
  const one = (i) => `
    <section class="look-one">
      <div class="look-head"><b>${NAMES[i]}</b>${i === shown
        ? `<span class="muted-xs">In use</span>`
        : `<button type="button" class="btn btn-secondary btn-xs" data-look="${i}" ${attrs}>Use this one</button>`}</div>
      <div class="look-text">${marked[i]}</div>
    </section>`;
  return `<div class="look-both">${one(0)}${one(1)}</div>${notes ? `<details class="look-notes"><summary>What the model noted</summary><div class="look-text">${escapeHtml(notes)}</div></details>` : ""}`;
}

/** The button in the row of an answer that has one version so far. */
export function lookButton(turn, idx) {
  if (!turn.content || turn.receipt?.second_look) return "";
  return `<button type="button" class="msg-act-btn" data-look="again" data-idx="${idx}" title="${LOOK_TITLE}">Look at it again</button>`;
}

/** The small row under an answer that has two versions. */
export function versionsHtml(turn, idx) {
  const look = turn.receipt?.second_look;
  if (!look) return "";
  const chip = (what, label, on) => `<button type="button" class="msg-act-btn${on ? " is-active" : ""}" data-look="${what}" data-idx="${idx}" aria-pressed="${on}">${label}</button>`;
  return `<div class="msg-versions" role="group" aria-label="Versions of this answer">${NAMES.map((n, i) => chip(i, n, !turn.comparing && look.shown === i)).join("")}${chip("both", "Compare", Boolean(turn.comparing))}</div>`;
}

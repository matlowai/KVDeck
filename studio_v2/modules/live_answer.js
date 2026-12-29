/**
 * The answer that is being written. Words come faster than the screen shows pictures, so the page draws once for each picture,
 * and only the texts of this answer: the rest of the conversation, and what the person has opened or marked there, stays as it is.
 */
import { growInto } from "./answer_text.js";

const lasted = (ms) => { const s = Math.max(0, Math.round(ms / 1000)); return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`; };

/** What the model does now: "think", "write", or "" when it has ended. The time of all its thinking is added up. */
export function nowDoes(turn, what, now = Date.now()) {
  if (turn.doing === what) return;
  if (turn.doing === "think") {
    turn.thinkMs = (turn.thinkMs || 0) + now - turn.thinkSince;
    turn.timed = turn.think; // another version of this answer has other thoughts, and no time is known for them
  }
  if (what === "think") turn.thinkSince = now;
  turn.doing = what;
}

const thinks = (turn) => Boolean(turn.streaming && turn.doing === "think");

/** The box with the thinking is open while the model thinks and folds up when it writes. What the person did with it counts more. */
export const thinkOpen = (turn) => turn.thinkByHand ?? thinks(turn);

export function thinkTitle(turn, now = Date.now()) {
  if (thinks(turn)) return `Thinking · ${lasted((turn.thinkMs || 0) + now - turn.thinkSince)}`;
  return turn.thinkMs && turn.timed === turn.think ? `Thought for ${lasted(turn.thinkMs)}` : "Thinking";
}

const QUIET_MS = 60_000; // a graphics card gives a first word within seconds, and a model that thinks or writes gives several in each

/** Something has come for this answer. `runs`: a step has begun (true), or KVDeck itself waits ("waits"), and nobody waits for the model meanwhile. */
export function heard(turn, runs, now = Date.now()) {
  turn.heardAt = now;
  turn.runs = runs;
}

/** Nothing comes from the model server. A server can keep the line open without a word, so this is the only sign of it. */
function quietLine(turn, now) {
  const since = turn.heardAt; // set too when it was asked
  if (!turn.streaming || turn.runs || !since || now - since < QUIET_MS) return "";
  const at = new Date(since).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return `Nothing has come from the model server since ${at} (${lasted(now - since)}). It can take that long to read a long text. Stop ends it.`;
}

/** The line below: only while there is nothing else to see. */
export function waitLine(turn, now = Date.now(), asks = 0) {
  if (asks) return "It waits for your answer to the question below.";
  const quiet = quietLine(turn, now);
  if (quiet) return quiet;
  if (turn.runs === true) return `This step is running · ${lasted(now - (turn.heardAt || now))}`;
  if (thinks(turn)) return "";
  if (turn.doing === "write") return `${turn.answerWith || "It"} is writing…`;
  return `Waiting for the first word · ${lasted(now - (turn.askedAt || now))}`;
}

/** The coding agent repeats itself. It says what KVDeck does about it now, so it goes when the answer ends. */
export const circleLine = (turn) => (turn.streaming && turn.circle) || "";

/** More words. After a step of an agent they begin a new paragraph, unless they go on with a sentence that the step cut in two. */
export function addWords(turn, part, words) {
  const text = String(words), first = turn.afterStep?.[part] && turn[part] && text.trim();
  turn[part] += first && !/^\s/.test(text) ? `\n\n${text}` : text;
  if (first) turn.afterStep[part] = false;
}

/** A step of an agent: a command, a file that it reads or writes. */
export function addStep(turn, text) {
  turn.step = text;
  (turn.steps ||= []).push(text);
  turn.afterStep = { think: true, content: true };
}

/** A step in words: the tool, and what for. */
export const stepWords = (tool, args) => [tool, args?.command || args?.path].filter(Boolean).join(" · ").slice(0, 160);

/** The steps of an answer that this page has seen, or of one that was there before the page was opened. */
const stepsOf = (turn) => (turn.steps?.length || turn.streaming || !turn.receipt?.coding_agent ? turn.steps || [] : (turn.receipt.tool_events || []).map((e) => stepWords(e.tool, e.arguments)));

/** What it has done so far: the last step, and all of them for who opens the list. */
export function stepsHtml(turn, esc) {
  const steps = stepsOf(turn);
  if (!steps.length) return "";
  const title = turn.streaming ? `Step ${steps.length}: ${steps[steps.length - 1]}` : `${steps.length} ${steps.length === 1 ? "step" : "steps"}`;
  return `<details class="msg-steps"${turn.stepsOpen ? " open" : ""}><summary>${esc(title)}</summary><ol>${steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol></details>`;
}

/** Is the person at the end, or has scrolled up to read? */
export const atEnd = (box) => box.scrollHeight - box.scrollTop - box.clientHeight < 60;

/** Put the texts into the row of this answer. False: the row has other parts by now and has to be made anew. */
export function fillRow(row, turn, bodyHtml, asks = 0) {
  const box = row?.querySelector(".msg-think");
  const think = row?.querySelector(".msg-think pre");
  const body = row?.querySelector(".msg-body");
  if (!body || Boolean(think) !== Boolean(turn.think)) return false;
  if (think) {
    const follow = atEnd(think);
    if (think.textContent !== turn.think) think.textContent = turn.think;
    if (box.open !== thinkOpen(turn)) box.open = thinkOpen(turn);
    box.querySelector("summary").textContent = thinkTitle(turn);
    if (follow) think.scrollTop = think.scrollHeight;
  }
  const line = row.querySelector(".msg-wait");
  if (line) line.textContent = waitLine(turn, Date.now(), asks);
  const html = bodyHtml(turn);
  if (row.shownBody !== html) growInto(body, (row.shownBody = html));
  return true;
}

/** `draw(turn)` at the next picture, however often it is asked for until then. */
export function createLiveAnswer(draw, nextPicture = (f) => requestAnimationFrame(f)) {
  let waiting = null;
  return (turn) => {
    if (!waiting) nextPicture(() => {
      const last = waiting;
      waiting = null;
      if (last.streaming) draw(last); // it may have ended meanwhile, and then the page has been drawn
    });
    waiting = turn;
  };
}

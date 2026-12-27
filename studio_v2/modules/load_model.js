/**
 * "Unload X and load Y?": KVDeck ends one model server and starts another, after one yes of the person (kvlink/studio/loading.py).
 *
 * The question stands under the model that was pressed, in the menu and in the settings' list. What is being done and what came of it
 * stands at the box for the question, below the menu, and above the settings' list. The server keeps it until it was read.
 */
import { escapeHtml } from "./utils.js";

/** Off, and KVDeck knows how it is started. */
export const canLoad = (b) => Boolean(b?.can_load) && b.state !== "runs" && b.state !== "loads";

const short = (model) => String(model || "").split("/").pop();
const button = (what, value, text, kind = "ghost") => `<button type="button" class="btn btn-${kind} btn-xs" data-load="${what}" data-load-value="${escapeHtml(value)}">${escapeHtml(text)}</button>`;
const lines = (text) => String(text).split("\n").map((l) => `<div>${escapeHtml(l)}</div>`).join("");

export function secondsInWords(s) {
  const n = Math.max(0, Math.floor(s));
  return n < 100 ? `${n} s` : `${Math.floor(n / 60)} min ${n % 60} s`;
}

/** Under one row: the open question about it, or why it cannot be asked. */
export function questionHtml(state, b) {
  const { asked: q, refused } = state.load || {};
  const off = b.seen && canLoad(b) ? button("forget", b.id, "Take it off the list") : "";
  if (refused?.row === b.id) return `<div class="load-box" role="alert">${lines(refused.text)}<div class="popover-row">${button("no", "", "Close")}${off}</div></div>`;
  if (q?.row !== b.id) return "";
  const how = !q.command ? "" : q.confirmed
    ? `<details><summary>How it is started</summary><pre>${escapeHtml(q.command)}</pre></details>`
    : `<div>KVDeck has not started it with this command before:</div><pre>${escapeHtml(q.command)}</pre>`;
  return `
    <div class="load-box" role="group" aria-label="${escapeHtml(q.title)}" tabindex="-1" data-load-question="1">
      <strong>${escapeHtml(q.title)}</strong>
      ${q.lines.map((l) => `<div>${escapeHtml(l)}</div>`).join("")}
      ${how}
      <div class="popover-row">${button("yes", "", q.yes, "primary")}${q.beside ? button("yes", "beside", q.beside, "secondary") : ""}${button("no", "", q.no)}${off}</div>
    </div>`;
}

/** Beside a row that KVDeck has loaded itself. */
export const unloadHtml = (b) => (b.ours && b.state === "runs" ? `<button type="button" class="btn btn-ghost btn-xs" data-load="unload" data-load-value="${escapeHtml(b.id)}" aria-label="Unload ${escapeHtml(short(b.model_id))}">Unload</button>` : "");

function doing({ phase, model, old, ends, waits_for: work }) {
  const [now, before] = [short(model), short(old)];
  if (phase === "checks") return now ? `KVDeck looks whether ${now} can be loaded` : `KVDeck looks at ${before}`;
  if (phase === "waits_for_end") return `${now} is loaded as soon as ${before} has ended. End it where it was started`;
  if (phase === "waits_for_work") return `Waits until this has ended: ${work || "the work of now"}`;
  if (phase === "ends") return `${short(ends) || before} is being unloaded`;
  return phase === "back" ? `${before} is being loaded again` : `${now} is being loaded`;
}

/** What is being done, or what came of it. Empty: nothing. */
export function progressHtml(state) {
  const now = state.load?.now || {};
  if (now.phase) {
    const acts = [
      now.phase === "waits_for_work" ? button("stop", "", "Stop it now", "secondary") : "",
      now.phase === "ends" ? button("end", "", "End it now", "secondary") : "",
      now.can_cancel ? button("cancel", now.phase, "Cancel") : "",
    ].join("");
    return `
      <div class="load-now">
        <div>${escapeHtml(doing(now))}<span aria-hidden="true">, <span data-load-seconds="1">${secondsInWords(now.seconds || 0)}</span></span>.${now.questions_wait && now.model ? " A question that you send now is answered after that." : ""}</div>
        <div class="load-line" data-load-line="1" aria-hidden="true">${escapeHtml(now.line || "")}</div>
        ${acts ? `<div class="popover-row">${acts}</div>` : ""}
      </div>`;
  }
  const said = [now.said, now.why].filter(Boolean).join("\n");
  const refused = state.load?.refused; // a press that failed and belongs to no row
  if (!said) return refused && !refused.row ? `<div class="load-now">${lines(refused.text)}<div class="popover-row">${button("no", "", "Close")}</div></div>` : "";
  return `
    <div class="load-now">
      ${lines(said)}
      <div class="popover-row">${now.again ? button(now.unload ? "unload" : "ask", now.again, "Ask again", "secondary") : ""}${button("seen", "", "Got it")}</div>
    </div>`;
}

/** Drawn anew, the keyboard stays where it was. */
export function keepingFocus(el, draw) {
  const at = el.contains?.(el.ownerDocument?.activeElement) ? el.ownerDocument.activeElement : null;
  const what = at?.dataset?.load, value = at?.dataset?.loadValue, row = at?.dataset?.localModel || at?.dataset?.pmBackbone;
  const caret = at?.dataset?.addServerAddress && [at.selectionStart, at.selectionEnd];
  draw();
  if (caret) {
    const field = el.querySelector("[data-add-server-address]");
    field?.focus({ preventScroll: true });
    field?.setSelectionRange(...caret);
  }
  if (!what && !row) return;
  const same = [...el.querySelectorAll("[data-load], [data-local-model], [data-pm-backbone]")];
  same.find((b) => (what ? b.dataset.load === what && b.dataset.loadValue === value : (b.dataset.localModel || b.dataset.pmBackbone) === row))?.focus({ preventScroll: true });
}

/**
 * `send(body)`: the server's answer {question, state}. `render()`: draws menu, settings and the line at the box. `models()`: asks which models run now.
 * `loaded()`: the model that the person has pressed answers. `stop()`: ends the work that is waited for.
 */
export function createLoadModel({ state, send, render, models, loaded, stop, doc = globalThis.document, every = setInterval, never = clearInterval }) {
  const at = (state.load ||= { now: {}, asked: null, refused: null });
  const told = (now) => JSON.stringify([now.phase, now.said, now.why, now.waits_for, now.questions_wait, now.ends]);
  let began = 0, timer = null, beats = 0, pressed = false;

  function take(now = {}) {
    const before = at.now;
    at.now = now;
    began = Date.now() - 1000 * (now.seconds || 0); // the server counts: a phone's clock may be another
    if (now.phase && !timer) timer = every(beat, 1000); // the seconds go on by the clock
    if (!now.phase && timer) {
      never(timer);
      timer = null;
    }
    if (told(before) === told(now)) return show();
    render();
    if (!before.phase || now.phase) return undefined;
    models();
    const mine = pressed;
    pressed = false;
    if (mine && now.again) return ask(now.again, Boolean(now.unload), now.why);
    return mine && now.ok && now.model ? loaded() : undefined;
  }

  function show() {
    doc.querySelectorAll("[data-load-seconds]").forEach((el) => { el.textContent = secondsInWords((Date.now() - began) / 1000); });
    doc.querySelectorAll("[data-load-line]").forEach((el) => { el.textContent = at.now.line || ""; });
  }

  /** Nothing tells when another program has printed a line: so it is asked for, every other second and only while the page is in sight. */
  function beat() {
    show();
    if ((beats += 1) % 2 === 0 && doc.visibilityState !== "hidden") look();
  }

  const look = () => send({}).then((res) => take(res.state)).catch(() => {});

  async function ask(row, unload = false, why = "") {
    try {
      const { question } = await send({ ask: row, unload });
      [at.asked, at.refused] = [{ ...question, row, lines: [...(why ? [why] : []), ...question.lines] }, null];
      if (at.now.said) take((await send({ seen: true })).state); // whoever asks the next question has read the last answer
    } catch (err) {
      [at.asked, at.refused] = [null, { row, text: err.message }];
    }
    render();
    const box = [...doc.querySelectorAll("[data-load-question]")].find((el) => el.offsetParent);
    box?.scrollIntoView?.({ block: "nearest" });
    box?.focus?.({ preventScroll: true });
  }

  async function yes(beside) {
    const { token, row } = at.asked || {};
    if (!token) return;
    try {
      const { question, state: now } = await send({ yes: token, beside });
      at.asked = question.token ? { ...question, row } : null; // it has to be asked again, and says why
      pressed = !question.token;
      take(now);
    } catch (err) {
      [at.asked, at.refused] = [null, { row, text: err.message }];
    }
  }

  const acts = {
    ask: (row) => ask(row),
    unload: (row) => ask(row, true),
    yes: (how) => yes(how === "beside"),
    no: () => { at.asked = at.refused = null; },
    forget: async (row) => { await send({ forget: row }); at.asked = at.refused = null; await models(); },
    cancel: async (phase) => take((await send({ cancel: phase })).state),
    end: async () => take((await send({ end_now: true })).state),
    seen: async () => take((await send({ seen: true })).state),
    stop: () => stop(),
  };

  async function press(btn) {
    btn.disabled = true;
    await new Promise((r) => { setTimeout(r, 0); }); // the page has to see first where the press was, or it closes the menu
    try {
      await acts[btn.dataset.load](btn.dataset.loadValue);
    } catch (err) {
      at.refused = { row: at.asked?.row || "", text: err.message };
    }
    btn.disabled = false;
    render();
  }

  function wire() {
    doc.addEventListener("click", (ev) => {
      const btn = ev.target.closest?.("[data-load]");
      if (btn && acts[btn.dataset.load]) press(btn);
    });
  }

  return { ask, look, wire, take };
}

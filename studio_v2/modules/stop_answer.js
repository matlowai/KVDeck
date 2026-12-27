/**
 * Stop: ends the answer that is running, by button or Esc.
 *
 * The server is told and writes down what there is, so the mark is the same after a reload and in another tab. The page
 * waits for that a few seconds at most. Then it stops listening by itself and says what it knows.
 */
export const WAIT_MS = 5000;
const STILL_BUSY = "Stopped. One step could not be interrupted and is still ending; nothing is written after it.";
const NO_REPLY = "This page stopped listening, but KVDeck did not reply. The model may still be writing.";

/** What stands under a stopped answer, from its receipt; empty for any other. */
export function stoppedLine(turn) {
  const mark = turn?.receipt?.stopped;
  if (!mark) return "";
  if (mark.note) return mark.note;
  if (mark.ended) return `${turn.content ? "KVDeck was closed while this was being written." : "KVDeck was closed before an answer came."} ${mark.done || ""}`.trim();
  const n = mark.files?.length || 0;
  const files = n ? ` · ${n} changed file${n > 1 ? "s stay" : " stays"} changed` : "";
  return (turn.content ? "Stopped" : "Stopped before the first word") + files;
}

/** Does something else on the page want Esc: an open dialog, menu or bigger view, or a field other than the chat's? */
export function escIsTaken(doc) {
  const shown = (el) => el.getClientRects().length > 0;
  const open = 'dialog[open], [role="dialog"], [role="alertdialog"], [aria-modal="true"], [role="menu"], [role="listbox"]';
  if (doc.body.classList.contains("timeline-focus-mode") || [...doc.querySelectorAll(open)].some(shown)) return true;
  const el = doc.activeElement;
  if (!el || el.id === "chat-input") return false;
  return el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT", "IFRAME"].includes(el.tagName);
}

export function createStopper({ stopOnServer, onChange = () => {}, silence = () => {}, isSpeaking = () => false, doc = globalThis.document }) {
  let run = null; // the answer that is running in this page

  /** One answer begins. `signal` belongs to its request, `named` takes the name that the server gave it. */
  function begin() {
    const ctl = new AbortController();
    const mine = { id: "", ctl, stopping: false, note: "", kept: false, over: null };
    mine.ended = new Promise((done) => (mine.over = done));
    run = mine;
    onChange();
    return {
      signal: ctl.signal,
      named: (id) => (mine.id = id || ""),
      /** Why the page went on without the server's last word; empty if it has come. */
      note: () => mine.note,
      /** The server has it and will write it into the conversation. */
      kept: () => mine.kept,
      end() {
        mine.over();
        if (run === mine) run = null;
        onChange();
      },
    };
  }

  async function stop() {
    if (isSpeaking()) silence();
    const mine = run;
    if (!mine || mine.stopping) return;
    mine.stopping = true;
    onChange();
    let timer;
    const late = new Promise((done) => (timer = setTimeout(done, WAIT_MS, null)));
    const told = mine.id ? stopOnServer(mine.id).catch(() => null) : null;
    const ended = mine.ended.then(() => "ended");
    const reply = await Promise.race([told, late, ended]);
    // If the server says that it has ended, its last words are on their way.
    const last = reply?.ok && !reply.running ? await Promise.race([ended, late]) : reply;
    if (last !== "ended") {
      mine.kept = Boolean(reply?.ok);
      mine.note = mine.kept ? STILL_BUSY : NO_REPLY;
      mine.ctl.abort();
    }
    clearTimeout(timer);
  }

  function onKey(ev, taken) {
    if (ev.key !== "Escape" || ev.isComposing || ev.keyCode === 229 || ev.defaultPrevented || taken) return;
    if (!run && !isSpeaking()) return;
    ev.preventDefault();
    stop();
  }

  function wire() {
    doc.querySelectorAll("[data-stop-answer]").forEach((b) => b.addEventListener("click", stop));
    let taken = false; // looked at before anybody closes what is open
    doc.defaultView.addEventListener("keydown", (ev) => ev.key === "Escape" && (taken = escIsTaken(doc)), true);
    doc.defaultView.addEventListener("keydown", (ev) => onKey(ev, taken));
  }

  /** The buttons as they have to look now. */
  function show() {
    doc.querySelectorAll("[data-stop-answer]").forEach((b) => {
      const had = doc.activeElement === b;
      b.classList.toggle("is-hidden", !run);
      b.setAttribute("aria-disabled", String(Boolean(run?.stopping)));
      b.setAttribute("aria-label", run?.stopping ? "Stopping" : "Stop answer");
      if (had && !run) doc.getElementById("chat-input")?.focus();
    });
  }

  return {
    begin, stop, wire, show, onKey,
    /** While an answer is being stopped: a promise for its end. */
    ending: () => (run?.stopping ? run.ended : null),
  };
}

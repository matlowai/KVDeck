/**
 * Undo and Redo of an editor: first what was typed, then the last saved step in this file, whoever saved it.
 *
 * The browser's own Undo knows only typing and forgets it with every other file. Here each file keeps its typing as long as the
 * page is open. A saved step is taken back by the server, which never writes over a text that came later. What stood in the editor
 * before can be brought back with Redo, so one press too many loses nothing.
 */

// path -> {text, back, forth, saves, ...}: `back` and `forth` are changes {at, was, is}, `saves`: how often this text was saved since
const histories = new Map();
const MOST = 1000; // changes that a file keeps

function change(from, to) {
  let at = 0;
  const shorter = Math.min(from.length, to.length);
  while (at < shorter && from[at] === to[at]) at++;
  let end = 0;
  while (end < shorter - at && from[from.length - 1 - end] === to[to.length - 1 - end]) end++;
  return { at, was: from.slice(at, from.length - end), is: to.slice(at, to.length - end) };
}

const kindOf = (type) => (/^insert(Composition)?Text$/.test(type || "") ? "typed" : /^deleteContent/.test(type || "") ? "deleted" : "");

/**
 * @param textarea  the editor
 * @param undoButton, redoButton
 * @param file      () => the file in the editor, with `path` and `originalContent` (what is on disk as far as the editor knows)
 * @param settled   () => a promise for the end of a save that is running
 * @param lastStep  (path) => the last saved step that changed this file: {event_id, label, ts, agent, files (others in it)}, or null
 * @param takeBack  (event_id) => {ok, error}
 * @param open      (path, {fromDisk}) => opens the file in the editor; `fromDisk`: even if there is unsaved text of it
 * @param say       (text) => the editor's status line
 * @param tell      (text) => the same where it can be read whole on a phone too, for what happened to the file on disk
 */
export function mountUndo({ textarea, undoButton, redoButton, file, settled, lastStep, takeBack, open, say, tell }) {
  let busy = false;
  let warned = null; // the step whose other files were named

  function here() {
    const f = file();
    if (!f) return null;
    if (!histories.has(f.path)) histories.set(f.path, { text: textarea.value, back: [], forth: [], saves: 0, kind: "", at: 0, letters: 0 });
    return histories.get(f.path);
  }

  function show() {
    const h = here();
    const typed = Boolean(h) && (h.back.length > 0 || textarea.value !== file().originalContent);
    undoButton.disabled = !h || busy;
    undoButton.title = typed ? "Undo typing (Ctrl+Z)" : "Undo the last saved step in this file (Ctrl+Z)";
    redoButton.hidden = !h?.forth.length;
  }

  /** The text in the editor is another one now. Letters that follow each other quickly are one change. */
  function note(type = "") {
    const h = here();
    if (!h || busy) return;
    const now = textarea.value;
    if (now !== h.text) {
      const kind = kindOf(type);
      const last = h.back.at(-1);
      const goesOn = kind && kind === h.kind && Date.now() - h.at < 1000 && last && h.letters < 40;
      if (goesOn) {
        h.back.pop();
        h.back.push(change(h.text.slice(0, last.at) + last.was + h.text.slice(last.at + last.is.length), now));
      } else h.back.push(change(h.text, now));
      if (h.back.length > MOST) h.back.shift();
      Object.assign(h, { text: now, forth: [], kind, at: Date.now(), letters: goesOn ? h.letters + 1 : 1 }); // counted, because with several cursors a letter changes much
      warned = null;
    }
    show();
  }

  function put(h, text, caret) {
    Object.assign(h, { text, kind: "" });
    textarea.value = text;
    textarea.setSelectionRange(caret, caret);
    textarea.dispatchEvent(new Event("input")); // the editor's own marks and counts
    show();
  }

  const swap = (text, at, out, put_) => text.slice(0, at) + put_ + text.slice(at + out.length);

  async function undo() {
    if (!file() || busy) return;
    note();
    const h = here();
    const { originalContent } = file();
    if (!h.back.length && !h.saves && h.text !== originalContent) h.back.push(change(originalContent, h.text)); // typed before this page knew it
    const c = h.back.pop();
    if (!c) return undoSaved(h);
    h.forth.push(c);
    put(h, swap(h.text, c.at, c.is, c.was), c.at + c.was.length);
    say("Took back typing");
  }

  function redo() {
    const h = here();
    if (busy || !h?.forth.length) return;
    const c = h.forth.pop();
    h.back.push(c);
    put(h, swap(h.text, c.at, c.was, c.is), c.at + c.is.length);
    say("Brought back");
  }

  async function undoSaved(h) {
    const { path } = file();
    const before = h.text;
    // All typing is taken back, also what was saved on the way. Then the saves of it go in one step, until the file is this text again.
    let left = before === file().originalContent ? 1 : h.saves;
    let said = "";
    let took = false;
    busy = true;
    textarea.readOnly = true;
    show();
    try {
      await settled();
      do {
        const step = await lastStep(path);
        if (!step) {
          said ||= "Nothing more to take back in this file";
          break;
        }
        if (step.files.length && warned !== step.event_id) {
          warned = step.event_id;
          said = `The last step here also changed ${step.files.slice(0, 3).join(", ")}${step.files.length > 3 ? ` and ${step.files.length - 3} more` : ""}. Press Undo again to take all of it back.`;
          break;
        }
        const res = await takeBack(step.event_id);
        if (!res?.ok) {
          said = res?.error || "This step cannot be taken back";
          break;
        }
        h.saves = Math.max(0, h.saves - 1);
        await open(path, { fromDisk: true });
        took = true;
        const time = new Date(step.ts * 1000).toTimeString().slice(0, 5);
        said = `Took back: ${step.label}${step.agent ? " by the model" : ""}, ${time}`;
      } while (--left > 0 && textarea.value !== before);
      if (took) await open(path); // the text that was unsaved may be the one on disk now
    } catch (err) {
      said = err.message;
    } finally {
      busy = false;
      textarea.readOnly = false;
    }
    if (file()?.path === path && textarea.value !== before) {
      h.forth.push(change(textarea.value, before));
      Object.assign(h, { text: textarea.value, kind: "" });
      said += ". Redo brings the text back into the editor";
    }
    show();
    say(said);
    tell(said);
  }

  undoButton.addEventListener("click", undo);
  redoButton.addEventListener("click", redo);
  // The editor keeps the cursor, and a phone its keyboard.
  for (const b of [undoButton, redoButton]) b.addEventListener("mousedown", (ev) => ev.preventDefault());
  textarea.addEventListener("beforeinput", (ev) => {
    if (!/^history/.test(ev.inputType)) return;
    ev.preventDefault();
    if (ev.inputType === "historyUndo") undo();
    else redo();
  });

  return {
    note, undo, redo, show,

    /** Ctrl+Z, Ctrl+Shift+Z and Ctrl+Y. True: it was one of them. */
    key(ev) {
      const key = ev.key.toLowerCase();
      if (!(ev.ctrlKey || ev.metaKey) || ev.altKey || !(key === "z" || (key === "y" && !ev.shiftKey))) return false;
      ev.preventDefault();
      if (key === "z" && !ev.shiftKey) undo();
      else redo();
      return true;
    },

    /** A file has been opened, or read again. If it holds another text than its history, that one is over. */
    opened() {
      const f = file();
      if (busy || !f) return;
      if (histories.has(f.path) && histories.get(f.path).text !== textarea.value) histories.delete(f.path);
      show();
    },

    /** Files have other names now: `to(path)` says which. */
    renamed(to) {
      const all = [...histories];
      histories.clear();
      for (const [path, h] of all) histories.set(to(path), h);
    },

    /** `from`: the name that the file had before this save. */
    saved(f, from) {
      const h = histories.get(from);
      if (h && from !== f.path) {
        histories.delete(from);
        histories.set(f.path, h);
      }
      if (h) h.saves += 1;
      show();
    },
  };
}

/**
 * What else can be done with a loaded file, for both pages: take it out, or forget it. The little window says of each what goes and
 * what stays.
 *
 * `forget(id)` and `takeOut(id)` ask the server with the person's token and throw what it refuses; `say(text, isError)` is the page's
 * short message, `changed()` lets the page draw anew. Without `takeOut` the file has been taken out before.
 */
import { button, make, sureButton } from "/kept_by_undo.js";

export const TAKE_OUT = "The model no longer has it. The file stays on the disk, and you can load it again quickly.";
export const FORGET =
  "For good: its text goes from the model's memory, the model server, what is stored behind it, Undo and the texts that Undo kept under its name, and notes about it go from all conversations. They are found by the name of the file and by its words, so a note about something else can go too. None of this can be taken back. The file itself stays on the disk. The conversation stays too, and its record on this computer, with what the model read, printed or noted. Answers that quote the file go to the model again with your next questions, but not what it thought with the file in front of it; a new conversation begins without them.";

/** For the person, from the server's answer. Another KVDeck that still has the text is told of by a notice of its own. */
export function saidOf(res) {
  const again = res.read_again?.length || 0;
  return [
    `${res.forgotten} is forgotten.`,
    again && `${again} ${again === 1 ? "file that was stored behind it is" : "files that were stored behind it are"} stored anew.`,
    res.soon,
  ].filter(Boolean).join(" ");
}

/** What became of the notes, and those that stay, one by one with their conversation. */
export function openNotes(res, doc = document) {
  const { lines = [], stay = [] } = res.notes || {};
  if (!lines.length) return;
  const box = windowNamed(doc, "forget-notes", `Notes about ${res.forgotten}`);
  for (const line of lines) box.append(make(doc, "p", line, "margin:0;padding:6px 14px;font-size:13px;"));
  const list = make(doc, "ul", "", "margin:6px 0 14px;padding:0 14px 0 32px;font-size:13px;overflow-wrap:anywhere;");
  for (const n of stay) {
    const row = make(doc, "li", n.text);
    row.append(make(doc, "div", n.where, "opacity:.7;font-size:12px;"));
    list.append(row);
  }
  if (stay.length) box.append(list);
  box.showModal();
}

function windowNamed(doc, id, name) {
  doc.getElementById(id)?.remove();
  const box = doc.createElement("dialog");
  box.id = id;
  box.setAttribute("aria-label", name);
  box.style.cssText = "width:min(460px,calc(100vw - 24px));max-width:none;max-height:85vh;padding:0;border-radius:10px;border:1px solid #888;box-sizing:border-box;";
  const head = make(doc, "div", "", "display:flex;gap:8px;align-items:center;padding:10px 14px;");
  head.append(make(doc, "strong", name, "flex:1;min-width:0;overflow-wrap:anywhere;"), button(doc, "Close", () => box.close()));
  box.append(head);
  box.addEventListener("close", () => box.remove());
  doc.body.append(box);
  return box;
}

export function openFileActions({ id, name, takeOut, forget, say, changed = () => {} }, doc = document) {
  const box = windowNamed(doc, "file-actions", name);
  const does = (act, done, begin = () => {}) => {
    box.close();
    begin();
    return act(id).then((res) => say(done(res)), (err) => say(err.message, true)).then(changed);
  };
  const row = (words, b) => {
    const el = make(doc, "div", "", "display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 14px;border-top:1px solid #8886;");
    el.append(make(doc, "div", words, "flex:1 1 220px;min-width:0;font-size:13px;"), b);
    return el;
  };
  if (takeOut) box.append(row(TAKE_OUT, button(doc, "Take out", () => does(takeOut, () => `${name} is taken out`))));
  box.append(row(FORGET, sureButton(doc, "Forget", "Forget for good", () => {
    const now = windowNamed(doc, "forget-now", `Forgetting ${name}`);
    now.append(make(doc, "p", "Studio looks through the notes of all conversations. You can go on meanwhile.", "margin:0;padding:6px 14px 14px;font-size:13px;"));
    Object.assign(now.style, { position: "fixed", top: "16px", zIndex: 1000 });
    const gone = () => now.remove();
    return does((i) => forget(i).then((res) => { gone(); return res; }, (err) => { gone(); throw err; }), (res) => { openNotes(res, doc); return saidOf(res); }, () => now.show());
  })));
  box.showModal();
}

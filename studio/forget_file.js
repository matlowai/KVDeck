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
  "For good: its text goes from the model's memory, the model server, what is stored behind it, Undo and the texts that Undo kept under its name. The file itself, recorded turns and past answers stay. This cannot be taken back.";

/** For the person, from the server's answer. Another KVDeck that still has the text is told of by a notice of its own. */
export function saidOf(res) {
  const again = res.read_again?.length || 0;
  return [
    `${res.forgotten} is forgotten.`,
    again && `${again} ${again === 1 ? "file that was stored behind it is" : "files that were stored behind it are"} stored anew.`,
    res.soon,
  ].filter(Boolean).join(" ");
}

export function openFileActions({ id, name, takeOut, forget, say, changed = () => {} }, doc = document) {
  doc.getElementById("file-actions")?.remove();
  const box = doc.createElement("dialog");
  box.id = "file-actions";
  box.setAttribute("aria-label", name);
  box.style.cssText = "width:min(460px,calc(100vw - 24px));max-width:none;max-height:85vh;padding:0;border-radius:10px;border:1px solid #888;box-sizing:border-box;";
  const head = make(doc, "div", "", "display:flex;gap:8px;align-items:center;padding:10px 14px;");
  head.append(make(doc, "strong", name, "flex:1;min-width:0;overflow-wrap:anywhere;"), button(doc, "Close", () => box.close()));
  const does = (act, done) => {
    box.close();
    return act(id).then((res) => say(done(res)), (err) => say(err.message, true)).then(changed);
  };
  const row = (words, b) => {
    const el = make(doc, "div", "", "display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 14px;border-top:1px solid #8886;");
    el.append(make(doc, "div", words, "flex:1 1 220px;min-width:0;font-size:13px;"), b);
    return el;
  };
  box.append(head);
  if (takeOut) box.append(row(TAKE_OUT, button(doc, "Take out", () => does(takeOut, () => `${name} is taken out`))));
  box.append(row(FORGET, sureButton(doc, "Forget", "Forget for good", () => does(forget, saidOf))));
  box.addEventListener("close", () => box.remove());
  doc.body.append(box);
  box.showModal();
}

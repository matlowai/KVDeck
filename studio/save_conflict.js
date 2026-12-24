/**
 * An open file was changed, renamed or deleted outside while somebody typed in it. The typed text stays in the editor
 * until the person says what to do. As long as that does not happen, nothing of this is seen.
 */

/**
 * @param host      where the line stands, hidden until it is needed
 * @param textarea  the editor
 * @param open      (path) => {ok}: loads a file into the editor
 * @param save      ({hash, to}) => saves what is in the editor. `hash`: the text that it may replace ("": there must be no file),
 *                  `to`: under another path
 */
export function mountSaveConflict({ host, textarea, open, save }) {
  function show(text, buttons) {
    const line = document.createElement("span");
    line.textContent = text;
    host.replaceChildren(line, ...buttons.map(([label, title, run]) => {
      const btn = document.createElement("button");
      btn.className = "btn btn-xs";
      btn.textContent = label;
      btn.title = title;
      btn.addEventListener("click", () => run(btn));
      return btn;
    }));
    host.hidden = false;
  }

  function close() {
    host.replaceChildren();
    host.hidden = true;
  }

  async function takeFromDisk(path) {
    let other = textarea.value;
    if (!(await open(path))?.ok) return;
    if (other === textarea.value) return;
    let mine = true;
    show("This is the text from disk.", [["Show my text again", "Nothing is saved until you press Save", (btn) => {
      [textarea.value, other] = [other, textarea.value];
      mine = !mine;
      host.firstChild.textContent = mine ? "This is the text from disk." : "This is your text. It is not saved yet.";
      btn.textContent = mine ? "Show my text again" : "Show the one from disk again";
      textarea.dispatchEvent(new Event("input"));
    }]]);
  }

  return {
    close,
    /** What is wrong with a save that failed, as one sentence, with the choices. "": something else went wrong. */
    show(err, path) {
      const now = err?.payload?.conflicts?.find((c) => c.path === path);
      if (err?.status !== 409 || !now) return "";
      const name = (p) => p.split("/").pop();
      const short = now.moved_to && name(now.moved_to) === name(path) ? (p) => p : name;  // the sentence has the whole path
      const again = [`Make ${short(path)} again`, "Saves your text as a new file under the old name", () => save({ hash: "" })];
      const hash = now.current_hash || now.moved_hash;
      let text;
      if (hash) {
        const to = now.current_hash ? path : now.moved_to;
        text = `Not saved: ${path} ${to === path ? "was changed outside this editor" : `is ${to} now, and was changed there`}. Your text is still here.`;
        show(text, [
          ["Load the text from disk", "You can still come back to yours", () => takeFromDisk(to)],
          ["Keep mine", "Saves your text. Undo brings the other one back", () => save({ hash, to })],
        ]);
      } else if (now.moved_to) {
        text = `Not saved: ${path} is ${now.moved_to} now. Your text is still here.`;
        show(text, [[`Save as ${short(now.moved_to)}`, "Saves your text in the renamed file", () => save({ to: now.moved_to })], again]);
      } else {
        text = `Not saved: ${path} is not there any more. It was deleted or moved. Your text is still here.`;
        show(text, [again]);
      }
      return text;
    },
  };
}

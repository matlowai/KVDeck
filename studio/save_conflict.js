/**
 * Text that was typed and not saved. It stays in the page, for each file, until it is saved or dropped by a button:
 * when another file is opened, another view, or the other editor. Only a reload of the page ends it.
 *
 * And if an open file was changed, renamed or deleted outside meanwhile, the typed text stays in the editor until the
 * person says what to do. As long as nothing of this happens, nothing of it is seen.
 */

// path -> the file as its editor has it (with the hash of the text it was opened from). `text`: what is typed,
// `other`: a second text behind it, `shows`: which of the two is in the editor, "mine" or "disk".
const kept = new Map();
const MINE = "This is your text. It is not saved yet.";

/**
 * @param host      where the line stands, hidden until it is needed
 * @param textarea  the editor
 * @param open      (path) => {ok}: loads a file into the editor
 * @param save      ({hash, to}) => saves what is in the editor. `hash`: the text that it may replace ("": there must be no file),
 *                  `to`: under another path
 * @param file      () => the file that is in the editor
 * @param changed   (paths) => the files with unsaved text are others now
 */
export function mountSaveConflict({ host, textarea, open, save, file, changed }) {
  /** `text` is what stands in the editor for this file now. */
  function note(f, text) {
    if (f) update(() => {
      f.text = text;
      const unsaved = text !== f.originalContent || (f.other !== undefined && f.other !== f.originalContent);
      for (const [path, one] of kept) if (one === f && !(unsaved && path === f.path)) kept.delete(path);
      if (unsaved) kept.set(f.path, f);
    });
  }

  function update(change) {
    const before = [...kept.keys()].join("\n");
    change();
    const now = [...kept.keys()];
    if (now.join("\n") !== before) changed(now);
  }

  /** `f` shows the text from disk, and `typed` waits behind it. */
  function putBehind(f, typed) {
    update(() => kept.delete(f.path));
    Object.assign(f, { other: typed, shows: "disk" });
    note(f, f.text ?? f.originalContent);
  }

  /** What the person typed, also while the text from disk is shown. */
  const typedIn = (f) => (f.shows === "disk" && f.text === f.originalContent ? f.other ?? f.text : f.text);

  function show(text, buttons, quiet = false) {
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
    host.role = quiet ? "status" : "alert";
    host.hidden = false;
  }

  function close() {
    host.replaceChildren();
    host.hidden = true;
  }

  async function takeFromDisk(path) {
    const was = file();
    if (!(await open(path))?.ok || file().path !== path) return;
    const typed = typedIn(was);
    update(() => kept.forEach((one, at) => one === was && kept.delete(at)));
    if (typed === textarea.value) return;
    putBehind(file(), typed);
    showBoth();
  }

  /** The line for a file with two texts. */
  function showBoth() {
    const f = file();
    const disk = f.shows === "disk";
    show(disk ? "This is the text from disk." : MINE, [
      [disk ? "Show my text again" : "Show the one from disk again", "Nothing is saved until you press Save", () => {
        [textarea.value, f.other, f.shows] = [f.other, textarea.value, disk ? "mine" : "disk"];
        note(f, textarea.value);
        showBoth();
        host.querySelector?.("button")?.focus();
        textarea.dispatchEvent(new Event("input"));
      }],
      ...(disk ? [["Drop my text", "Your unsaved text of this file goes away", () => {
        f.other = undefined;
        note(f, textarea.value);
        close();
      }]] : []),
    ], true);
  }

  return {
    close,
    note,
    putBehind,
    typedIn,
    paths: () => [...kept.keys()],

    /** Files have other names now: `to(path)` says which. What was typed in them goes along. */
    renamed: (to) => update(() => {
      const all = [...kept.values()];
      kept.clear();
      for (const f of all) kept.set(f.path = to(f.path), f);
    }),

    /** The person does not want the unsaved text of this file any more. */
    drop: (path) => update(() => kept.delete(path)),

    /** The unsaved text of a file that is being opened, if there is one. `data`: the file as it is on disk now. */
    kept(path, data) {
      const f = kept.get(path);
      if (!f || !data) return f;
      f.gone = Boolean(data.gone);
      if (f.gone) return f;
      const fresh = { originalContent: data.content, contentHash: data.content_hash, revision: data.revision || 1 };
      if (f.shows === "mine" && f.other === f.originalContent) f.other = undefined; // it may be old: read it again when it is asked for
      if (f.shows === "disk" && f.text === f.originalContent) Object.assign(f, fresh, { text: data.content });
      if (f.text !== data.content || (f.other ?? data.content) !== data.content) return f;
      update(() => kept.delete(path)); // somebody saved the same
      return undefined;
    },

    /** The file cannot be read. If it is not there any more but has unsaved text, it can still be opened. */
    gone(err, path) {
      if (err?.status !== 404 || !kept.has(path)) throw err;
      return { path, gone: true };
    },

    /** The quiet line above a text that comes back unsaved. */
    showKept() {
      const f = file();
      if (kept.get(f.path) !== f) return;
      if (f.other !== undefined) showBoth();
      else if (f.gone) {
        show(`${MINE} ${f.path} is not there any more.`, [["Drop my text", "Your unsaved text of this file goes away", () => {
          textarea.value = f.originalContent;
          note(f, f.originalContent);
          close();
          textarea.dispatchEvent(new Event("input"));
        }]], true);
      } else show(MINE, [["Show the text from disk", "You can still come back to yours", () => takeFromDisk(f.path)]], true);
    },

    /** `f` was saved. What was typed since then is still unsaved, and so is a text typed in a file that has its new name. */
    saved(f) {
      f.other = undefined;
      const old = kept.get(f.path);
      if (old && old !== f) putBehind(f, typedIn(old));
      else note(f, f.text ?? f.originalContent);
      if (f !== file()) return;
      if (f.other === undefined) close();
      else showBoth();
    },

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

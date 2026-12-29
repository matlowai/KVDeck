/**
 * The editor of the code view: CodeMirror in the place of a plain text field.
 *
 * The field stays in the page, unseen. Its text, selection and focus are led to CodeMirror, and what is typed there is told as an `input`
 * of the field. So saving, unsaved texts (/save_conflict.js), Undo (/undo_here.js) and cutting work with either, and if this file or
 * CodeMirror cannot be loaded, the plain field is still there.
 *
 * Undo is not CodeMirror's: ours goes on after a save, and back over the steps of the agent.
 */
import { look } from "./code_box_look.js";

const WORDS = {
  Find: "Find", next: "Next", previous: "Previous", all: "Mark all", "match case": "Same case", regexp: "Pattern (regular expression)", "by word": "Whole words",
  replace: "Replace", "replace all": "Replace all", close: "Close", "Go to line": "Go to line", go: "Go",
};

const CODEMIRROR = new URL("../vendor/codemirror.js", import.meta.url).href;
export const isMarkup = (path) => /\.(md|markdown|mdx|txt)$/i.test(path || "");

/** `kind` of a change for Undo: letters that follow each other go back as one word. */
export function inputTypeOf(event = "") {
  if (event.startsWith("input.type")) return "insertText";
  return event.startsWith("delete") ? "deleteContentBackward" : "";
}

/** The part that differs, so that a new text leaves the marks, the folds and the place on the screen alone where it is the same. */
export function smallestChange(from, to) {
  if (from === to) return null;
  const most = Math.min(from.length, to.length);
  let start = 0;
  while (start < most && from.charCodeAt(start) === to.charCodeAt(start)) start++;
  let end = 0;
  while (end < most - start && from.charCodeAt(from.length - 1 - end) === to.charCodeAt(to.length - 1 - end)) end++;
  return { from: start, to: from.length - end, insert: to.slice(start, to.length - end) };
}

/** Each place that differs by itself, as CodeMirror finds them (12 ms for 6,300 lines). What stands between two of them stays where it is too. */
export function changesBetween({ EditorState, unifiedMergeView, getChunks }, from, to) {
  const state = EditorState.create({ doc: to, extensions: unifiedMergeView({ original: from }) });
  const changes = getChunks(state).chunks.flatMap(({ fromA, fromB, changes: parts }) =>
    parts.map((c) => ({ from: fromA + c.fromA, to: fromA + c.toA, insert: to.slice(fromB + c.fromB, fromB + c.toB) })));
  return EditorState.create({ doc: from }).update({ changes }).newDoc.toString() === to ? changes : smallestChange(from, to) || [];
}

/** Two or four blanks, or a Tab: what the lines of this text begin with. Without any: two. */
export function indentOf(text) {
  const steps = new Map();
  let last = 0;
  for (const line of text.slice(0, 200000).split("\n")) {
    if (!line.trim()) continue;
    if (line[0] === "\t") {
      steps.set("\t", (steps.get("\t") || 0) + 1);
      continue;
    }
    const now = line.length - line.trimStart().length;
    const step = now - last;
    if (step === 2 || step === 4 || step === 8) steps.set(" ".repeat(step), (steps.get(" ".repeat(step)) || 0) + 1);
    last = now;
  }
  return [...steps].sort((a, b) => b[1] - a[1])[0]?.[0] || "  ";
}

/** The name at this place of a line, and before a point what it belongs to: {name, owner}. In a tag it can have a "-": <my-button>. */
export function nameAt(line, at) {
  for (const words of [/(?<=<\/?)[A-Za-z][\w-]*/g, /[\p{L}_$][\p{L}\p{N}_$]*/gu]) {
    for (const m of line.matchAll(words)) {
      if (m.index <= at && at <= m.index + m[0].length) return { name: m[0], owner: /([\p{L}_$][\p{L}\p{N}_$]*)\??\.$/u.exec(line.slice(0, m.index))?.[1] || "" };
    }
  }
  return null;
}

/** Whether `take`, a command of CodeMirror, would do something and leave the text as it is. It is tried on a stand-in, so nothing happens. */
export function changesNothing(take, { state }) {
  let now = state;
  const did = take({ state, dispatch: (...specs) => { now = now.update(...specs).state; } });
  return did && now.doc.eq(state.doc);
}

/** Whether plain words stand here: in a text, or in a comment. The list of words does not come by itself then, as in VS Code: "harbour" and Enter
 * would become the "Harbour" from above, without a new line. Ctrl+Space brings it everywhere. */
export const amongWords = ({ syntaxTree }, path, { state, pos }) => isMarkup(path) || /comment/i.test(syntaxTree(state).resolveInner(pos, -1).name);

/** Which lines of `a` and `b` are the same, in order: [[i, j], ...] (longest common sequence). */
function sameLines(a, b) {
  if (a.length * b.length > 1e6) return []; // a file written anew: a table of a million cells takes 10 ms at each key, and all of it is new anyway
  const long = Array.from({ length: a.length + 1 }, () => new Uint32Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--) long[i][j] = a[i] === b[j] ? long[i + 1][j + 1] + 1 : Math.max(long[i + 1][j], long[i][j + 1]);
  const out = [];
  for (let i = 0, j = 0; i < a.length && j < b.length;) {
    if (a[i] === b[j]) out.push([i++, j++]);
    else if (long[i + 1][j] >= long[i][j + 1]) i++;
    else j++;
  }
  return out;
}

/**
 * What is new in a text: start of a line -> "added", "changed", or "gone" where lines were deleted. `chunks`: the places that differ, as CodeMirror
 * says it. It compares letters, so between them can be lines that are the same in both.
 */
export function newLines(chunks, before, doc) {
  const found = new Map();
  const lines = (text, from, to) => (from >= to ? [] : text.sliceString(from, Math.min(to, text.length)).split("\n").slice(0, to > text.length ? undefined : -1));
  for (const { fromA, toA, fromB, toB } of chunks) {
    const [a, b] = [lines(before, fromA, toA), lines(doc, fromB, toB)];
    const first = doc.lineAt(Math.min(fromB, doc.length)).number;
    let [i, j] = [0, 0];
    for (const [x, y] of [...sameLines(a, b), [a.length, b.length]]) {
      for (let n = j; n < y; n++) found.set(doc.line(first + n).from, x > i ? "changed" : "added");
      if (y === j && x > i) found.set(doc.line(Math.min(first + y, doc.lines)).from, "gone");
      [i, j] = [x + 1, y + 1];
    }
  }
  return found;
}

/**
 * @param field  the <textarea>
 * @param place    ({line, column, cursors, selected, language, indent}): for the status line, when the cursor or the file is another one
 * @param wrapping (on): long lines are broken now, or not any more
 * @param look     (path): a mark beside a changed line was pressed
 * @param go       ("defined" or "used"): where the name at the cursor begins, or all places with it
 */
export async function createCodeBox(field, { place = () => {}, wrapping = () => {}, look: lookAt = () => {}, go = () => {} } = {}) {
  const cm = await import(CODEMIRROR);
  const { EditorView, EditorState, Compartment, Decoration, GutterMarker, StateEffect, StateField, keymap } = cm;
  const parts = Object.fromEntries(["language", "rights", "wrap", "indent", "name"].map((n) => [n, new Compartment()]));
  const places = new Map(); // path -> where the person was in it
  let path = "";
  let language = "";
  let ours = false; // a change that nobody typed
  let known = { doc: null, text: "" };

  // ---- what the model has of this file, and lines that somebody points at ----
  class Bar extends GutterMarker {
    constructor(tier) { super(); this.tier = tier; }
    eq(other) { return other.tier === this.tier; }
    toDOM() {
      const bar = document.createElement("span");
      bar.className = `code-has ${this.tier}`;
      bar.title = "The model has this line in its memory";
      return bar;
    }
  }
  class Hidden extends GutterMarker {
    eq(other) { return other instanceof Hidden; }
    toDOM() {
      const bar = document.createElement("span");
      bar.className = "code-has code-has-not";
      bar.title = "Hidden from the model";
      return bar;
    }
  }
  const hiddenHere = new Hidden();
  const setTier = StateEffect.define();
  const setHidden = StateEffect.define();
  const setLines = StateEffect.define();
  const tier = StateField.define({
    create: () => null,
    update: (now, tr) => tr.effects.reduce((v, e) => (e.is(setTier) ? e.value && new Bar(e.value) : v), now),
  });
  /** Whole lines with a mark, told as [[first, last], ...]. They move along when something is typed above them. */
  const markedLines = (effect, attributes) => {
    const mark = Decoration.line({ attributes });
    return StateField.define({
      create: () => Decoration.none,
      update(now, tr) {
        for (const e of tr.effects) {
          if (!e.is(effect)) continue;
          const doc = tr.state.doc, marks = [];
          for (const [first, last] of e.value) for (let n = first; n <= Math.min(last, doc.lines); n++) marks.push(mark.range(doc.line(n).from));
          return Decoration.set(marks, true);
        }
        return now.map(tr.changes);
      },
      provide: (f) => EditorView.decorations.from(f),
    });
  };
  const shownLines = markedLines(setLines, { class: "code-shown" });
  const hiddenLines = markedLines(setHidden, { class: "code-hidden", title: "Hidden from the model" });
  const memory = cm.gutter({
    class: "code-memory",
    lineMarker(view, line) {
      let hidden = false;
      view.state.field(hiddenLines).between(line.from, line.from, () => { hidden = true; });
      return hidden ? hiddenHere : view.state.field(tier);
    },
    lineMarkerChange: (update) => [tier, hiddenLines].some((f) => update.startState.field(f) !== update.state.field(f)),
    initialSpacer: () => new Bar(""),
  });

  // ---- lines that are new or changed since the text `before` ----
  class Mark extends GutterMarker {
    constructor(kind, since) { super(); [this.kind, this.since] = [kind, since]; }
    eq(other) { return other.kind === this.kind && other.since === this.since; }
    toDOM() {
      const bar = document.createElement("span");
      bar.className = `code-new ${this.kind}`;
      bar.title = `${{ added: "New", changed: "Changed", gone: "Lines were deleted here" }[this.kind]} since ${this.since}. Press for before and after`;
      return bar;
    }
  }
  let since = "";
  const setBefore = StateEffect.define();
  /** CodeMirror's comparison, kept in a state of its own that nobody sees, and led along with each change. */
  const compared = StateField.define({
    create: () => ({ side: null, before: null, marks: cm.RangeSet.empty }),
    update(now, tr) {
      let { side, before } = now;
      const set = tr.effects.find((e) => e.is(setBefore));
      if (set) before = cm.Text.of((set.value ?? "").split("\n"));
      if (set) side = set.value === null ? null : EditorState.create({ doc: tr.state.doc, extensions: cm.unifiedMergeView({ original: set.value, mergeControls: false }) });
      else if (!tr.docChanged || !side) return now;
      else side = side.update({ changes: tr.changes }).state;
      const marks = side ? [...newLines(cm.getChunks(side)?.chunks || [], before, side.doc)].map(([at, kind]) => new Mark(kind, since).range(at)) : [];
      return { side, before, marks: cm.RangeSet.of(marks, true) };
    },
  });
  const news = cm.gutter({
    class: "code-news",
    markers: (view) => view.state.field(compared).marks,
    initialSpacer: () => new Mark("spacer", ""),
    domEventHandlers: { mousedown: (_, __, ev) => Boolean(ev.target.closest(".code-new")) && (lookAt(path), true) },
  });

  // ---- the field ----
  function toField(ev, more = {}) {
    const copy = new ev.constructor(ev.type, {
      key: ev.key, code: ev.code, ctrlKey: ev.ctrlKey, metaKey: ev.metaKey, altKey: ev.altKey, shiftKey: ev.shiftKey,
      clientX: ev.clientX, clientY: ev.clientY, inputType: ev.inputType, cancelable: true, bubbles: false, ...more,
    });
    field.dispatchEvent(copy);
    if (copy.defaultPrevented) ev.preventDefault();
    return copy.defaultPrevented;
  }
  const events = EditorView.domEventHandlers({
    keydown: (ev) => (ev.ctrlKey || ev.metaKey) && /^[szy]$/i.test(ev.key) && toField(ev),
    beforeinput: (ev) => /^history/.test(ev.inputType) && toField(ev),
    contextmenu: (ev) => toField(ev),
    mousedown(ev) { // Ctrl and a click on a name. With Alt it is one more cursor
      if (!(ev.ctrlKey || ev.metaKey) || ev.altKey || ev.button) return false;
      const at = view.posAtCoords({ x: ev.clientX, y: ev.clientY });
      const line = at === null ? null : view.state.doc.lineAt(at);
      if (!line || !nameAt(line.text, at - line.from)) return false;
      change({ selection: { anchor: at } });
      go("defined");
      return true;
    },
  });

  function tellPlace() {
    const { doc, selection } = view.state;
    const { head, empty } = selection.main;
    const line = doc.lineAt(head);
    const selected = selection.ranges.reduce((n, r) => n + r.to - r.from, 0);
    place({ line: line.number, column: head - line.from + 1, cursors: selection.ranges.length, selected: empty ? 0 : selected, language, indent: view.state.facet(cm.indentUnit), path });
  }

  const words = (at) => (at.explicit || !amongWords(cm, path, at) ? cm.completeAnyWord(at) : null); // made once: CodeMirror knows its sources again by that
  const box = document.createElement("div");
  box.className = "code-box";
  field.after(box);
  const view = new EditorView({
    parent: box,
    state: EditorState.create({
      doc: field.value,
      extensions: [
        cm.Prec.highest(events),
        ...look(cm),
        keysOf(cm, keymap, () => setWrap(!wrapped), go),
        tier, shownLines, hiddenLines, memory,
        cm.lineNumbers(), compared, news, cm.highlightActiveLineGutter(), cm.foldGutter({ openText: "⌄", closedText: "›" }), cm.codeFolding(),
        cm.highlightSpecialChars(), cm.drawSelection(), cm.dropCursor(), cm.highlightActiveLine(), cm.rectangularSelection(), cm.crosshairCursor(),
        cm.indentOnInput(), cm.bracketMatching(), cm.closeBrackets(), cm.autocompletion(), cm.highlightSelectionMatches(), cm.search({ top: true }), howMany(cm), EditorState.phrases.of(WORDS),
        EditorState.allowMultipleSelections.of(true),
        EditorState.languageData.of(() => [{ autocomplete: words }]),
        parts.language.of([]), parts.rights.of([]), parts.wrap.of([]), parts.indent.of([]), parts.name.of([]),
        cm.placeholder("Open a file at the left. Its text appears here."),
        EditorView.updateListener.of((u) => {
          if (u.docChanged && !ours) {
            const type = inputTypeOf(u.transactions.map((tr) => tr.annotation(cm.Transaction.userEvent)).find(Boolean));
            field.dispatchEvent(new InputEvent("input", { inputType: type }));
          }
          if (u.docChanged || u.selectionSet) tellPlace();
        }),
      ],
    }),
  });

  function change(spec) {
    ours = true;
    try { view.dispatch(spec); } finally { ours = false; }
  }
  let readOnly = false;
  const rights = () => change({ effects: parts.rights.reconfigure(EditorState.readOnly.of(readOnly || !path)) });

  Object.defineProperties(field, {
    value: {
      configurable: true,
      get() {
        if (known.doc !== view.state.doc) known = { doc: view.state.doc, text: view.state.doc.toString() };
        return known.text;
      },
      set(text) {
        if (path) places.set(path, { selection: view.state.selection, top: view.scrollDOM.scrollTop });
        const changes = smallestChange(field.value, String(text ?? "").replace(/\r\n?/g, "\n"));
        if (changes) change({ changes });
      },
    },
    selectionStart: { configurable: true, get: () => view.state.selection.main.from },
    selectionEnd: { configurable: true, get: () => view.state.selection.main.to },
    readOnly: { configurable: true, get: () => readOnly, set(on) { readOnly = Boolean(on); rights(); } },
    focus: { configurable: true, value: () => view.focus() },
    setSelectionRange: {
      configurable: true,
      value(from, to) {
        const end = view.state.doc.length;
        change({ selection: { anchor: Math.min(from, end), head: Math.min(to, end) }, scrollIntoView: true });
      },
    },
  });
  field.hidden = true;

  let wrapped = false;
  function setWrap(on) {
    wrapped = on;
    change({ effects: parts.wrap.reconfigure(on ? EditorView.lineWrapping : []) });
    wrapping(on);
  }
  rights();

  async function setLanguage(of) {
    const found = cm.LanguageDescription.matchFilename(cm.languages, of.split("/").pop());
    const support = found ? await found.load() : [];
    if (of !== path) return; // another file meanwhile
    language = found?.name || "Plain text";
    change({ effects: parts.language.reconfigure(support) });
    tellPlace();
  }

  return {
    view,
    setWrap,
    go,
    /** This file is in the field now. Where the person was in it before is shown again. */
    async opened(now) {
      if (now === path) return;
      path = now;
      const unit = indentOf(field.value);
      const { selection, top = 0 } = places.get(now) || {};
      const end = view.state.doc.length;
      const fits = selection && selection.ranges.every((r) => r.to <= end);
      change({
        selection: fits ? selection : { anchor: 0 },
        effects: [
          parts.indent.reconfigure([cm.indentUnit.of(unit), EditorState.tabSize.of(unit === "\t" ? 4 : unit.length)]),
          parts.name.reconfigure(EditorView.contentAttributes.of({ "aria-label": now ? `Text of ${now}` : "No file open" })),
          setLines.of([]),
          setBefore.of(null),
        ],
      });
      rights();
      view.requestMeasure({ read: () => {}, write: () => { view.scrollDOM.scrollTop = top; } });
      await setLanguage(now);
    },
    /** Files have other names now: `to(path)` says which. */
    renamed(to) {
      const all = [...places];
      places.clear();
      for (const [was, place] of all) places.set(to(was), place);
      if (to(path) === path) return undefined;
      path = to(path);
      change({ effects: parts.name.reconfigure(EditorView.contentAttributes.of({ "aria-label": `Text of ${path}` })) });
      return setLanguage(path);
    },
    /** Somebody else has written the file that is open: its new text. The cursor stays at its words, and these where they are on the screen. */
    renewed(text) {
      const changes = view.state.changes(changesBetween(cm, field.value, text));
      change({ changes, effects: view.scrollSnapshot().map(changes) });
    },
    /** What of the file the model has: the tier of its brick, or "". */
    setTier(name) {
      if ((view.state.field(tier)?.tier || "") !== (name || "")) change({ effects: setTier.of(name || null) });
    },
    /** The text that this file had before, to mark what is new since then. null: there is none. `words`: "the last commit". */
    setBefore(of, text, words) {
      if (of !== path) return;
      since = words;
      change({ effects: setBefore.of(text === null ? null : text.replace(/\r\n?/g, "\n")) });
    },
    /** Lines that the person hid from the model: [[first, last], ...]. */
    setHidden: (lines) => change({ effects: setHidden.of(lines || []) }),
    /** Point at lines, and bring them into sight. */
    show(range) {
      const at = view.state.doc.line(Math.max(1, Math.min(range.startLine, view.state.doc.lines))).from;
      change({ selection: { anchor: at }, effects: [setLines.of([[range.startLine, range.endLine]]), EditorView.scrollIntoView(at, { y: "center" })] });
    },
    /** Mark this part of a line and bring it into sight. */
    select({ line, column = 1, length = 0 }) {
      const { from, to } = view.state.doc.line(Math.max(1, Math.min(line, view.state.doc.lines)));
      const anchor = Math.min(from + column - 1, to);
      const all = cm.EditorSelection.range(anchor, Math.min(anchor + length, to));
      change({ selection: all, effects: EditorView.scrollIntoView(all, { y: "center" }) }); // all of it, not only where it begins
    },
    /** Where the cursor is, and the name there. */
    here() {
      const at = view.state.selection.main.head;
      const line = view.state.doc.lineAt(at);
      return { path, line: line.number, column: at - line.from + 1, name: "", owner: "", ...nameAt(line.text, at - line.from) };
    },
    async clip(what) {
      const { from, to } = view.state.selection.main;
      if (what === "paste") {
        const text = await navigator.clipboard.readText();
        view.dispatch(view.state.replaceSelection(text), { userEvent: "input.paste" });
      } else {
        if (from === to) return;
        await navigator.clipboard.writeText(view.state.sliceDoc(from, to));
        if (what === "cut") view.dispatch({ changes: { from, to }, userEvent: "delete.cut" });
      }
      view.focus();
    },
    destroy() {
      view.destroy();
      box.remove();
      for (const name of ["value", "selectionStart", "selectionEnd", "readOnly", "focus", "setSelectionRange"]) delete field[name];
    },
  };
}

/** "3 of 17" in the find row. */
function howMany(cm) {
  return cm.EditorView.updateListener.of(({ view, docChanged, selectionSet, transactions }) => {
    const row = cm.searchPanelOpen(view.state) && view.dom.querySelector(".cm-search");
    if (!row || !(docChanged || selectionSet || transactions.some((tr) => tr.effects.length) || !row.querySelector(".code-count"))) return;
    let label = row.querySelector(".code-count");
    if (!label) {
      label = Object.assign(document.createElement("span"), { className: "code-count" });
      label.setAttribute("role", "status");
      row.querySelector("[name=search]").after(label);
    }
    const query = cm.getSearchQuery(view.state);
    if (!query.valid) return void (label.textContent = query.search ? "This pattern is not complete" : "");
    const { from, to } = view.state.selection.main;
    let n = 0, at = 0;
    for (const found of { [Symbol.iterator]: () => query.getCursor(view.state) }) {
      n++;
      if (found.from === from && found.to === to) at = n;
    }
    label.textContent = n ? `${at || "?"} of ${n}` : "Not found";
  });
}

/** The keys that people know from VS Code. What the editor uses does not reach the page: Alt+Up is the previous talk there. */
function keysOf(cm, keymap, toggleWrap, go) {
  const run = (fn) => (view) => { fn(view); return true; };
  // The list of words offers what stands there already too. Enter would take that and make no new line, so the list goes first
  const [take, close] = ["Enter", "Escape"].map((key) => cm.completionKeymap.find((k) => k.key === key).run);
  const endLine = { key: "Enter", run: (view) => { if (changesNothing(take, view)) close(view); return false; } };
  const keys = [
    { key: "Mod-f", run: cm.openSearchPanel },
    { key: "Mod-h", run: run((view) => { cm.openSearchPanel(view); view.dom.querySelector(".cm-search [name=replace]")?.focus(); }) },
    { key: "F3", run: cm.findNext, shift: cm.findPrevious },
    { key: "Mod-g", run: cm.gotoLine },
    { key: "Mod-d", run: cm.selectNextOccurrence },
    { key: "Mod-Shift-l", run: cm.selectMatches },
    { key: "Mod-l", run: cm.selectLine },
    { key: "Mod-/", run: cm.toggleComment },
    { key: "Shift-Alt-a", run: cm.toggleBlockComment },
    { key: "Alt-ArrowUp", run: cm.moveLineUp, shift: cm.copyLineUp },
    { key: "Alt-ArrowDown", run: cm.moveLineDown, shift: cm.copyLineDown },
    { key: "Mod-Alt-ArrowUp", run: cm.addCursorAbove },
    { key: "Mod-Alt-ArrowDown", run: cm.addCursorBelow },
    { key: "Mod-Shift-k", run: cm.deleteLine },
    { key: "Mod-Enter", run: cm.insertBlankLine },
    { key: "Alt-z", run: run(toggleWrap) },
    { key: "F12", run: run(() => go("defined")), shift: run(() => go("used")) },
  ].map((k) => ({ ...k, stopPropagation: true, preventDefault: true }));
  return [
    cm.Prec.highest(keymap.of([endLine])), // before the keys of the list itself
    cm.Prec.high(keymap.of(keys)),
    keymap.of([...cm.closeBracketsKeymap, ...cm.completionKeymap, ...cm.searchKeymap, ...cm.foldKeymap, ...cm.defaultKeymap, cm.indentWithTab]),
  ];
}

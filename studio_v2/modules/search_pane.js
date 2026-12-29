/** Search for a text in all files of the project (Ctrl+Shift+F), and replace it (Ctrl+Shift+H): the second sheet of the pane beside the editor. */
import { requestJson } from "./api_client.js";
import { ask } from "./ask.js";
import { bringIntoSight, drawRows } from "./rows_in_sight.js";
import { escapeHtml } from "./utils.js";

const SWITCHES = [["case", "Aa", "Big and small letters differ"], ["word", "ab", "Whole words only"], ["regex", ".*", "Search with a pattern (regular expression)"]];

/** One place as a row: the line, with the found part marked. `piece`: a part of the line, in which the found text starts at `at`. `put`: what would
 * stand there instead. If it is to be replaced, the line as it will be stands below. */
export function placeHtml([line, , length, piece, at, put], replaced = false) {
  const cut = at > 14 ? at - 8 : 0; // the marked part has to be in sight in a narrow pane
  const line_ = (tag, words) => `<span class="search-text">${cut ? "…" : ""}${escapeHtml(piece.slice(cut, at))}<${tag}>${escapeHtml(words)}</${tag}>${escapeHtml(piece.slice(at + length))}</span>`;
  const found = piece.slice(at, at + length);
  const text = replaced ? `<span class="search-both">${line_("del", found)}${line_("ins", put.replaceAll("\n", "⏎"))}</span>` : line_("mark", found);
  return `<span class="search-line">${line}</span>${text}`;
}

/** The rows from top to bottom: each file, and below it its places unless it is closed. */
export function rowsOfHits(files, closed) {
  return files.flatMap((f) => [{ file: f }, ...(closed.has(f.path) ? [] : f.hits.map((hit) => ({ file: f, hit })))]);
}

const count = (n, one, many) => `${n.toLocaleString()} ${n === 1 ? one : many}`;

/** `onOpen(path, {line, column, length, stay})`, `unsaved()`: files with text that is not saved, `hand`: tells what was done, with its Undo */
export function createSearchPane({ onOpen, unsaved = () => [], hand = null }) {
  const $ = (id) => document.getElementById(id);
  const on = { case: false, word: false, regex: false };
  let found = [];
  let closed = new Set();
  let rows = [];
  let focus = 0;
  let asked = null; // the search that is under way
  let soon = 0;
  let last = "";
  let shown = ""; // the search whose answer is in the list
  let what = ""; // what is searched, without what is put there
  let replacing = false;
  let out = new Map(); // file -> {mark, all, hits: Set}: what the person leaves out. `mark`: the text for which they said so

  /** Some of its places were left out, but in another text: the places have other numbers now, so nobody knows any more which. */
  const changed = (file) => {
    const was = out.get(file.path);
    return Boolean(was && !was.all && was.hits.size && was.mark !== file.mark);
  };
  const fixed = (file) => file.stays || (unsaved().includes(file.path) ? "is not saved yet" : "");
  /** Why this file stays as it is, or "". */
  const stays = (file) => fixed(file) || (changed(file) ? "has changed, look again" : "");
  const isOut = (file, i) => Boolean(stays(file)) || Boolean(out.get(file.path)?.all) || Boolean(out.get(file.path)?.hits.has(i));
  /** {file, n} of what "Replace" would do now. */
  const toDo = () => found.map((file) => ({ file, n: file.hits.filter((_, i) => !isOut(file, i)).length })).filter(({ n }) => n);
  function leave({ file, hit }) {
    if (!replacing || fixed(file)) return;
    const all = file.hits.every((_, i) => isOut(file, i));
    const hits = new Set(all ? file.hits.keys() : out.get(file.path)?.hits);
    const i = file.hits.indexOf(hit);
    if (hit && !hits.delete(i)) hits.add(i);
    out.set(file.path, { mark: file.mark, all: !hit && !all, hits: hit ? hits : new Set() });
    draw();
  }

  function say(text) {
    const line = $("search-said");
    if (line) line.textContent = text;
  }
  function draw() {
    const list = $("search-list");
    if (!list) return;
    const go = $("btn-search-replace");
    if (go && replacing) {
      const all = toDo();
      const n = all.reduce((sum, d) => sum + d.n, 0);
      go.disabled = !n;
      go.textContent = n ? `Replace ${n.toLocaleString()} in ${count(all.length, "file", "files")}` : "Replace";
    }
    if (!rows.length) list.innerHTML = "";
    else drawRows(list, rows.length, (i) => {
      const { file, hit } = rows[i];
      const common = `id="search-row-${i}" role="treeitem" aria-level="${hit ? 2 : 1}" title="${escapeHtml(hit ? hit[3] : file.path)}"`;
      const name = file.path.split("/").pop();
      const why = replacing ? stays(file) : "";
      const off = replacing && (hit ? isOut(file, file.hits.indexOf(hit)) : file.hits.every((_, k) => isOut(file, k)));
      const words = off ? "Replace it after all" : "Leave it as it is";
      const leaves = !replacing || fixed(file) ? "" : `<button type="button" class="ws-file-load search-leave" tabindex="-1" data-leave aria-pressed="${off}" title="${words}" aria-label="${words}">${off ? "+" : "×"}</button>`;
      if (hit) return `<div class="ws-file-item search-hit${i === focus ? " is-focused" : ""}${off ? " is-out" : ""}" ${common}>${placeHtml(hit, replacing && !off)}${leaves}</div>`;
      return `<div class="ws-file-item is-folder${i === focus ? " is-focused" : ""}${off ? " is-out" : ""}" ${common} aria-expanded="${!closed.has(file.path)}"><span class="ws-file-arrow">›</span><span class="ws-file-name">${escapeHtml(name)} <span class="code-tab-from">${escapeHtml(file.path.slice(0, -name.length - 1))}</span></span>${why ? `<span class="search-stays">${escapeHtml(why)}</span>` : ""}<span class="ws-file-count">${file.hits.length}</span>${leaves}</div>`;
    });
    list.setAttribute?.("aria-activedescendant", rows.length ? `search-row-${focus}` : "");
  }
  function show() {
    rows = rowsOfHits(found, closed);
    focus = Math.max(0, Math.min(focus, rows.length - 1));
    draw();
  }

  async function run(again = false) {
    clearTimeout(soon);
    const query = $("search-query")?.value || "";
    const params = new URLSearchParams({ q: query, in: $("search-where")?.value || "", ...Object.fromEntries(Object.entries(on).map(([k, v]) => [k, v ? "1" : "0"])) });
    const now = String(params);
    if (replacing) params.set("replace", "1");
    if (replacing) params.set("put", $("search-with")?.value || "");
    if (!again && String(params) === last) return;
    if (now !== what) out = new Map(); // another text: what was left out of the last one says nothing
    [last, what] = [String(params), now];
    asked?.abort(); // the server stops searching when nobody waits
    if (!query) {
      found = [];
      say("");
      return show();
    }
    const mine = (asked = new AbortController());
    if (!again) say("Searching…");
    try {
      const got = await requestJson(`/api/studio/files/search?${params}`, { signal: mine.signal });
      if (mine !== asked) return;
      [found, shown] = [got.files, String(params)];
      if (!again) {
        [closed, focus] = [new Set(), 0];
        if ($("search-list")) $("search-list").scrollTop = 0;
      }
      const n = found.reduce((sum, f) => sum + f.hits.length, 0);
      const places = `${count(n, "place", "places")} in ${count(found.length, "file", "files")}`;
      say(got.more ? `The first ${places}. There are more: search for a longer text, or in fewer files.` : n ? places : `Not found in ${got.looked_at.toLocaleString()} files`);
    } catch (err) {
      if (mine !== asked || err.name === "AbortError") return;
      found = [];
      say(err.message);
    }
    show();
  }

  async function replace() {
    const all = toDo();
    const query = $("search-query").value;
    const put = $("search-with").value;
    if (!all.length || last !== shown) return; // what is seen is not yet the answer to what stands in the fields
    const n = all.reduce((sum, d) => sum + d.n, 0);
    const files = all.map(({ file }) => ({ path: file.path, mark: file.mark, hits: file.hits.length, skip: [...(out.get(file.path)?.hits || [])] }));
    const send = (more) => requestJson("/api/studio/files/by_hand/replace", { method: "POST", body: { query, put, ...on, files, ...more } });
    const question = `Replace ${count(n, "place", "places")} in ${count(all.length, "file", "files")} with ${put ? `“${put}”` : "nothing"}?`;
    try {
      const { text } = await send({ look: true }); // what Undo cannot do
      if (!(await ask(text ? `${question} ${text}` : question, [["Replace", true], ["Cancel", null]]))) return;
      await hand.tell(await send());
    } catch (err) {
      say(err.message);
    }
  }
  function showReplace(yes) {
    replacing = yes;
    $("search-put")?.classList.toggle("is-hidden", !yes);
    $("search-list")?.classList.toggle("is-replacing", yes);
    $("search-switches")?.querySelector("[data-replace]")?.setAttribute("aria-expanded", String(yes));
    run();
  }

  function press(i, stay = false) {
    const row = rows[i];
    if (!row) return;
    focus = i;
    if (!row.hit) {
      if (!closed.delete(row.file.path)) closed.add(row.file.path);
      return show();
    }
    draw();
    const [line, column, length] = row.hit;
    onOpen(row.file.path, { line, column, length, stay });
  }

  function wire() {
    const list = $("search-list");
    const box = $("search-switches");
    if (box) {
      box.innerHTML = SWITCHES.map(([id, sign, words]) => `<button type="button" class="btn btn-ghost btn-xs" data-search="${id}" aria-pressed="false" aria-label="${words}" title="${words}">${sign}</button>`).join("")
        + (hand ? '<button type="button" class="btn btn-ghost btn-xs" data-replace aria-expanded="false" aria-controls="search-put" aria-label="Replace" title="Replace (Ctrl+Shift+H)">⇄</button>' : "");
      box.addEventListener("click", (ev) => {
        if (ev.target.closest("[data-replace]")) {
          showReplace(!replacing);
          return void (replacing && $("search-with")?.focus());
        }
        const b = ev.target.closest("[data-search]");
        if (!b) return;
        on[b.dataset.search] = !on[b.dataset.search];
        b.setAttribute("aria-pressed", String(on[b.dataset.search]));
        run();
      });
    }
    $("btn-search-replace")?.addEventListener("click", replace);
    for (const id of ["search-query", "search-with", "search-where"]) {
      $(id)?.addEventListener("input", () => { clearTimeout(soon); soon = setTimeout(run, 250); }); // while somebody types, not one search for each letter
      $(id)?.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") run();
        else if (ev.key === "ArrowDown" && rows.length) { ev.preventDefault(); list.focus(); }
      });
    }
    list?.addEventListener("scroll", draw);
    list?.addEventListener("click", (ev) => {
      const el = ev.target.closest(".ws-file-item");
      if (!el) return;
      const i = Number(el.id.slice("search-row-".length));
      if (replacing && ev.target.closest("[data-leave]")) leave(rows[i]);
      else press(i);
    });
    list?.addEventListener("keydown", (ev) => {
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const row = rows[focus];
      const step = { ArrowDown: 1, ArrowUp: -1, Home: -Infinity, End: Infinity }[ev.key];
      if (step) focus = Math.max(0, Math.min(focus + step, rows.length - 1));
      else if (ev.key === "Enter" || ev.key === " ") press(focus, ev.key === " ");
      else if (ev.key === "Delete" && row && replacing) leave(row);
      else if (ev.key === "ArrowRight" && row && closed.has(row.file.path)) press(focus);
      else if (ev.key === "ArrowLeft" && row) {
        focus = rows.findIndex((r) => r.file === row.file);
        if (!row.hit && !closed.has(row.file.path)) press(focus);
      } else return;
      ev.preventDefault();
      if (step || ev.key === "ArrowLeft") { bringIntoSight(list, focus); draw(); }
    });
  }

  return {
    wire, draw, run,
    /** Files have changed. */
    again: () => ($("search-query")?.value ? run(true) : undefined),
    /** The field, with this text in it if there is one. `whole`: only as a whole word, with the same large and small letters. */
    start(text = "", { whole = false, replace: also = replacing } = {}) {
      const field = $("search-query");
      if (!field) return;
      if (also !== replacing) showReplace(also);
      if (text) field.value = text;
      if (whole) {
        on.case = on.word = true;
        for (const id of ["case", "word"]) $("search-switches")?.querySelector(`[data-search="${id}"]`)?.setAttribute("aria-pressed", "true");
      }
      field.focus();
      field.select();
      if (text) run();
    },
  };
}

/** Search for a text in all files of the project (Ctrl+Shift+F): the second sheet of the pane beside the editor. */
import { requestJson } from "./api_client.js";
import { bringIntoSight, drawRows } from "./rows_in_sight.js";
import { escapeHtml } from "./utils.js";

const SWITCHES = [["case", "Aa", "Big and small letters differ"], ["word", "ab", "Whole words only"], ["regex", ".*", "Search with a pattern (regular expression)"]];

/** One place as a row: the line, with the found part marked. `piece`: a part of the line, in which the found text starts at `at`. */
export function placeHtml([line, , length, piece, at]) {
  const cut = at > 14 ? at - 8 : 0; // the marked part has to be in sight in a narrow pane
  return `<span class="search-line">${line}</span><span class="search-text">${cut ? "…" : ""}${escapeHtml(piece.slice(cut, at))}<mark>${escapeHtml(piece.slice(at, at + length))}</mark>${escapeHtml(piece.slice(at + length))}</span>`;
}

/** The rows from top to bottom: each file, and below it its places unless it is closed. */
export function rowsOfHits(files, closed) {
  return files.flatMap((f) => [{ file: f }, ...(closed.has(f.path) ? [] : f.hits.map((hit) => ({ file: f, hit })))]);
}

/** `onOpen(path, {line, column, length, stay})` */
export function createSearchPane({ onOpen }) {
  const $ = (id) => document.getElementById(id);
  const on = { case: false, word: false, regex: false };
  let found = [];
  let closed = new Set();
  let rows = [];
  let focus = 0;
  let asked = null; // the search that is under way
  let soon = 0;
  let last = "";

  function say(text) {
    const line = $("search-said");
    if (line) line.textContent = text;
  }
  function draw() {
    const list = $("search-list");
    if (!list) return;
    if (!rows.length) list.innerHTML = "";
    else drawRows(list, rows.length, (i) => {
      const { file, hit } = rows[i];
      const common = `id="search-row-${i}" role="treeitem" aria-level="${hit ? 2 : 1}" title="${escapeHtml(hit ? hit[3] : file.path)}"`;
      const name = file.path.split("/").pop();
      if (hit) return `<div class="ws-file-item search-hit${i === focus ? " is-focused" : ""}" ${common}>${placeHtml(hit)}</div>`;
      return `<div class="ws-file-item is-folder${i === focus ? " is-focused" : ""}" ${common} aria-expanded="${!closed.has(file.path)}"><span class="ws-file-arrow">›</span><span class="ws-file-name">${escapeHtml(name)} <span class="code-tab-from">${escapeHtml(file.path.slice(0, -name.length - 1))}</span></span><span class="ws-file-count">${file.hits.length}</span></div>`;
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
    if (!again && String(params) === last) return;
    last = String(params);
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
      found = got.files;
      if (!again) {
        [closed, focus] = [new Set(), 0];
        if ($("search-list")) $("search-list").scrollTop = 0;
      }
      const n = found.reduce((sum, f) => sum + f.hits.length, 0);
      const places = `${n.toLocaleString()} ${n === 1 ? "place" : "places"} in ${found.length.toLocaleString()} ${found.length === 1 ? "file" : "files"}`;
      say(got.more ? `The first ${places}. There are more: search for a longer text, or in fewer files.` : n ? places : `Not found in ${got.looked_at.toLocaleString()} files`);
    } catch (err) {
      if (mine !== asked || err.name === "AbortError") return;
      found = [];
      say(err.message);
    }
    show();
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
      box.innerHTML = SWITCHES.map(([id, sign, words]) => `<button type="button" class="btn btn-ghost btn-xs" data-search="${id}" aria-pressed="false" aria-label="${words}" title="${words}">${sign}</button>`).join("");
      box.addEventListener("click", (ev) => {
        const b = ev.target.closest("[data-search]");
        if (!b) return;
        on[b.dataset.search] = !on[b.dataset.search];
        b.setAttribute("aria-pressed", String(on[b.dataset.search]));
        run();
      });
    }
    for (const id of ["search-query", "search-where"]) {
      $(id)?.addEventListener("input", () => { clearTimeout(soon); soon = setTimeout(run, 250); }); // while somebody types, not one search for each letter
      $(id)?.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") run();
        else if (ev.key === "ArrowDown" && rows.length) { ev.preventDefault(); list.focus(); }
      });
    }
    list?.addEventListener("scroll", draw);
    list?.addEventListener("click", (ev) => {
      const el = ev.target.closest(".ws-file-item");
      if (el) press(Number(el.id.slice("search-row-".length)));
    });
    list?.addEventListener("keydown", (ev) => {
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const row = rows[focus];
      const step = { ArrowDown: 1, ArrowUp: -1, Home: -Infinity, End: Infinity }[ev.key];
      if (step) focus = Math.max(0, Math.min(focus + step, rows.length - 1));
      else if (ev.key === "Enter" || ev.key === " ") press(focus, ev.key === " ");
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
    start(text = "", { whole = false } = {}) {
      const field = $("search-query");
      if (!field) return;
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

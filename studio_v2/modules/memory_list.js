/** What the model has in its memory, below the tree: each file with its size, and how much room all of it takes. */
import { escapeHtml } from "./utils.js";

const SHUT = "kvdeck_v2_memory_list_shut";
const number = (n) => Math.round(n || 0).toLocaleString("en-US");
const short = (n) => (n < 10000 ? number(n) : `${Number((n / 1000).toFixed(n < 100000 ? 1 : 0))}k`);

/** Which part of its file this is, so that two parts of one file can be told apart. Nothing for a whole file. */
export function partName(b) {
  if (!b?.file || (b.kind !== "subdoc" && !b.sliced)) return "";
  const file = b.file.split("/").pop();
  const label = b.kind !== "subdoc" ? "" : b.slice_label || (b.title?.startsWith(`${file} [`) ? b.title.slice(file.length + 2, -1) : "");
  const [, word, from, to] = label.match(/^(?:chars:|([^]*)@)(\d+)\.\.(\d+)$/) || [];
  return from ? `${word ? `${word}, ` : ""}characters ${from} to ${to}` : label || "a part";
}

/** The rows, the largest first. The map of the project and other texts of KVDeck's own have no file. */
export function memoryRows(bricks) {
  return (bricks || []).map((b) => ({
    id: b.id, path: b.file || "", tokens: b.tokens || 0, stays: Boolean(b.pinned), fixed: b.evictable === false,
    name: b.file ? b.file.split("/").pop() : b.tier === "T0" ? "Map of the project" : b.title || "Text of KVDeck",
    part: partName(b) || ((b.excised_ranges || []).length ? "with hidden lines" : ""),
  })).sort((a, b) => b.tokens - a.tokens);
}

const called = (r) => escapeHtml(r.name + (r.part ? `, ${r.part}` : ""));
const more = (r, words) =>
  `<button type="button" class="memory-act" data-memory-more="${escapeHtml(r.id)}" aria-haspopup="dialog" aria-label="${words} ${called(r)}" title="${words}">⋯</button>`;

/** `gone`: files that were taken out. KVDeck still has their texts, so they can be forgotten too. */
export function memoryHtml(rows, room, gone = []) {
  const all = rows.reduce((n, r) => n + r.tokens, 0);
  const said = `${number(all)}${room ? ` of ${number(room)}` : ""}`;
  return `<summary title="These files stand ready for the model with each question: ${said} tokens. The conversation needs room beside them">In the model's memory <span class="memory-room">${short(all)}${room ? ` of ${short(room)}` : ""}</span>
    ${room ? `<span class="memory-bar" aria-hidden="true"><span style="width:${Math.min(100, (all / room) * 100).toFixed(1)}%"></span></span>` : ""}</summary>
    <ul class="memory-rows">${rows.map((r) => {
      const words = `${r.path || r.name}${r.part ? `, ${r.part}` : ""}: ${number(r.tokens)} tokens`;
      const name = `${escapeHtml(r.name)}${r.part ? ` <span class="code-tab-from memory-part">${escapeHtml(r.part)}</span>` : ""}`;
      return `<li class="memory-row${r.fixed ? " is-fixed" : ""}" title="${escapeHtml(words)}">${r.path ? `<button type="button" class="memory-name" data-memory-open="${escapeHtml(r.path)}">${name}</button>` : `<span class="memory-name">${name}</span>`}
        <span class="memory-size">${number(r.tokens)}</span>${r.fixed ? "" : `
        <button type="button" class="memory-act" data-memory-keep="${escapeHtml(r.id)}" aria-pressed="${r.stays}" aria-label="Always keep ${called(r)}" title="${r.stays ? "It stays, also when room gets short (Pin). Press to let it go then" : "Keep it, also when room gets short (Pin)"}">${r.stays ? "★" : "☆"}</button>
        <button type="button" class="memory-act" data-memory-out="${escapeHtml(r.id)}" aria-label="Take ${called(r)} out of memory" title="Take out of memory. The file stays on the disk (Evict)">×</button>${more(r, "Take out or forget")}`}</li>`;
    }).join("") || '<li class="memory-row"><span class="memory-name">Nothing yet. Press + beside a file.</span></li>'}${gone.length ? `
      <li class="memory-row memory-gone">Taken out, still with KVDeck</li>${gone.map((r) => `<li class="memory-row is-gone" title="${escapeHtml(r.path || r.name)}${r.part ? `, ${escapeHtml(r.part)}` : ""}">
        <span class="memory-name">${escapeHtml(r.name)}${r.part ? ` <span class="code-tab-from memory-part">${escapeHtml(r.part)}</span>` : ""}</span><button type="button" class="memory-act" data-memory-back="${escapeHtml(r.id)}" aria-label="Load ${called(r)} again" title="Load it again">+</button>${more(r, "Forget")}</li>`).join("")}` : ""}</ul>`;
}

/** `id`: where it is drawn. Only the one under the tree remembers whether it was folded; the other one is a window that is opened to be read. */
export function createMemoryList({ onOpenFile, onTakeOut, onKeep, onMore, onBack }, id = "memory-list") {
  const host = () => document.getElementById(id);
  const folds = id === "memory-list";
  let drawn = "";
  return {
    set(bricks, room, vault = []) {
      const html = memoryHtml(memoryRows(bricks), room, memoryRows(vault.filter((b) => b.file)));
      if (html === drawn || !host()) return;
      const at = document.activeElement?.closest?.(".memory-row") && [...document.activeElement.attributes].find((a) => a.name.startsWith("data-memory"));
      host().innerHTML = drawn = html;
      if (at) (host().querySelector(`[${at.name}="${CSS.escape(at.value)}"]`) || host().querySelector("summary")).focus(); // for who works with the keyboard
    },
    wire() {
      if (!host()) return;
      host().open = !folds || globalThis.localStorage?.getItem(SHUT) !== "1";
      if (folds) host().addEventListener("toggle", () => globalThis.localStorage?.setItem(SHUT, host().open ? "0" : "1"));
      host().addEventListener("click", (ev) => {
        const d = ev.target.closest("button")?.dataset || {};
        if (d.memoryOpen) onOpenFile(d.memoryOpen);
        else if (d.memoryOut) onTakeOut(d.memoryOut);
        else if (d.memoryMore) onMore(d.memoryMore);
        else if (d.memoryBack) onBack(d.memoryBack);
        else if (d.memoryKeep) onKeep(d.memoryKeep, ev.target.closest("button").getAttribute("aria-pressed") !== "true");
      });
    },
  };
}

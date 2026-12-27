/**
 * How many files the model has in front of it, beside the box, and the list of them: open one, take it out, keep it.
 * The same list stands under the tree of files (memory_list.js); here it is where the question is typed.
 */
import { createMemoryList } from "./memory_list.js";

export function loadedWords(bricks, { without = false } = {}) {
  const n = new Set((bricks || []).flatMap((b) => (b.members?.length ? b.members : b.file ? [b.file] : []))).size;
  if (!n) return "No files loaded";
  return `${n.toLocaleString("en-US")} ${n === 1 ? "file" : "files"} loaded${without ? ", not sent along" : ""}`;
}

/** The line above the box, from three quarters of the model's room on. `level` names what was closed: it comes again only when it gets worse, or for another model. */
export function roomLine({ usedTokens = 0, contextLimit = 0, storesFiles = false } = {}) {
  const [used, limit] = [Number(usedTokens) || 0, Number(contextLimit) || 0];
  const pct = limit > 0 ? Math.round((used / limit) * 100) : 0;
  if (pct < 75) return { show: false, pct, level: "", message: "" };
  const over = pct > 100;
  const what = over && !storesFiles ? " KVDeck leaves some of them out of each question and says which." : " The conversation needs room beside them.";
  return {
    show: true, pct, level: `${limit} ${over ? "over" : "near"}`,
    message: `The loaded files take ${used.toLocaleString("en-US")} tokens, and the model takes ${limit.toLocaleString("en-US")} in all.${what}`,
  };
}

/** `acts`: what the list can do (code_view.js). `edit(path)`: opens a file in the editor. `opens()`: closes the other menus at the box. `stores()`: the server keeps files. */
export function createLoadedLine({ state, acts, stores, edit, opens, doc = globalThis.document }) {
  const $ = (id) => doc.getElementById(id);
  const list = createMemoryList({ ...acts, onOpenFile: (path) => { show(false); edit(path); } }, "loaded-list");
  let closed = "";

  function show(on) {
    if (on) opens();
    $("loaded-popover")?.classList.toggle("is-hidden", !on);
    $("btn-loaded")?.setAttribute("aria-expanded", String(on));
    if (on) $("loaded-list")?.querySelector("summary")?.focus();
  }
  const isOpen = () => !$("loaded-popover")?.classList.contains("is-hidden");

  function render() {
    const st = state.studioState;
    const words = loadedWords(st?.activeBricks, { without: state.policyMode === "legacy" });
    for (const id of ["btn-loaded", "btn-loaded-plus"]) if ($(id) && $(id).textContent !== words) $(id).textContent = words;
    const limit = state.topology?.brain?.active?.context_window || state.capabilities?.limits?.context_tokens;
    list.set(st?.activeBricks, limit, st?.vaultBricks);
    const line = roomLine({ usedTokens: st?.busSlotRibbon?.total_tokens, contextLimit: limit, storesFiles: stores() });
    if (!line.show) closed = "";
    $("context-wrap-banner")?.classList.toggle("is-hidden", !line.show || line.level === closed);
    if ($("context-wrap-msg")) $("context-wrap-msg").textContent = line.message;
    $("context-wrap-banner")?.setAttribute("data-level", line.level);
  }

  function wire() {
    list.wire();
    for (const id of ["btn-loaded", "btn-loaded-plus", "btn-context-wrap-show"]) $(id)?.addEventListener("click", () => show(id !== "btn-loaded" || !isOpen()));
    $("btn-context-wrap-dismiss")?.addEventListener("click", () => {
      closed = $("context-wrap-banner").dataset.level;
      $("context-wrap-banner").classList.add("is-hidden");
    });
    // On the way down: the other buttons at the box keep their clicks to themselves, and a row that is taken out is still part of the page here.
    doc.addEventListener("click", (ev) => isOpen() && !ev.target.closest("#loaded-popover, #btn-loaded") && show(false), true);
    doc.addEventListener("keydown", (ev) => {
      if (ev.key !== "Escape" || !isOpen()) return;
      ev.preventDefault();
      ev.stopPropagation(); // it does not end an answer as well
      show(false);
      $("btn-loaded")?.focus();
    }, true);
  }

  return { render, wire, show };
}

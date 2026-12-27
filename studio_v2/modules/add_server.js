/**
 * "Add a server…" under the local models of the menu: the person names an address, KVDeck asks it for its models and keeps it in the list
 * (`Known.add` in kvlink/studio/servers.py). The page sends an address, never a command.
 */
import { escapeHtml } from "./utils.js";

const at = (address) => String(address || "").replace(/^https?:\/\//, "");

/** Beside the first model of a server that was added here. The one in use stays: another has to be chosen first. */
export function takeOffHtml(b, all, active = {}) {
  if (!b.added) return "";
  const its = all.filter((x) => x.added && x.backend_url === b.backend_url);
  if (its[0] !== b || its.some((x) => x.id === active.id) || at(active.backend_url) === at(b.backend_url)) return "";
  const what = `Take ${at(b.backend_url)} off the list${its.length > 1 ? `, with its ${its.length} models` : ""}`;
  return `<button type="button" class="btn btn-ghost btn-xs" data-add-server="off" data-add-server-row="${escapeHtml(b.id)}" aria-label="${escapeHtml(what)}" title="${escapeHtml(what)}">${its.length > 1 ? `Remove all ${its.length}` : "Remove"}</button>`;
}

export function addServerHtml(state) {
  const { open, typed = "", asks, wrong, done } = state.addServer || {};
  if (!open) return `
      ${done ? `<div class="muted-xs who-said" role="status">${escapeHtml(done)}</div>` : ""}
      <button type="button" class="btn btn-ghost btn-xs who-add" data-add-server="open">Add a server…</button>`;
  return `
      <form class="load-box" data-add-server-form="1">
        <label for="add-server-address">Address of a model server on this computer or in your network</label>
        <input id="add-server-address" class="input input-sm" data-add-server-address="1" value="${escapeHtml(typed)}" placeholder="192.168.1.20:8000" inputmode="url" autocomplete="off" autocapitalize="off" spellcheck="false"${asks ? " readonly" : ""} />
        <div role="alert">${escapeHtml(wrong || "")}</div>
        <div class="popover-row">
          <button type="submit" class="btn btn-primary btn-xs"${asks ? " disabled" : ""}>${asks ? "Asking it…" : "Add"}</button>
          <button type="button" class="btn btn-ghost btn-xs" data-add-server="close">Cancel</button>
        </div>
      </form>`;
}

const short = (model) => String(model || "").split("/").pop();

/** What was added, in one line. */
export function addedLine(models = []) {
  const names = models.map(short);
  return names.length > 3 ? `Added, with ${names.length} models.` : `Added: ${names.join(", ")}.`;
}

/** `send(body)`: to the server. `models()`: draws the list anew. `render()`: draws the menu. */
export function createAddServer({ state, send, models, render, doc = globalThis.document }) {
  const now = (state.addServer ||= {});
  const field = () => doc.querySelector("[data-add-server-address]");
  let turn = 0; // whoever has pressed Cancel wants no answer any more

  function draw(focus = "") {
    render();
    const el = focus && doc.querySelector(focus);
    el?.focus?.({ preventScroll: true });
    (el?.closest?.("form") || el)?.scrollIntoView?.({ block: "nearest" });
  }

  async function add() {
    now.typed = (field()?.value ?? now.typed ?? "").trim();
    if (!now.typed || now.asks) return;
    const mine = (turn += 1);
    Object.assign(now, { asks: true, wrong: "" });
    draw();
    let added = null, wrong = "";
    try {
      ({ added } = await send({ add: now.typed }));
    } catch (err) {
      wrong = err.message;
    }
    if (added) await models();
    if (mine !== turn) return;
    Object.assign(now, { asks: false, wrong, open: !added, done: added ? addedLine(added) : "", typed: added ? "" : now.typed });
    draw(added ? "[data-add-server=open]" : "[data-add-server-address]");
  }

  const acts = {
    open: () => { Object.assign(now, { open: true, done: "", wrong: "" }); draw("[data-add-server-address]"); },
    close: () => { turn += 1; Object.assign(now, { open: false, asks: false, wrong: "" }); draw("[data-add-server=open]"); },
    off: async (row) => {
      try {
        await send({ forget: row });
        now.done = "";
        await models();
      } catch (err) {
        now.done = err.message;
      }
      draw("[data-add-server=open]");
    },
  };

  function wire() {
    doc.addEventListener("click", (ev) => {
      const btn = ev.target.closest?.("[data-add-server]");
      if (btn && acts[btn.dataset.addServer]) setTimeout(() => acts[btn.dataset.addServer](btn.dataset.addServerRow), 0); // the page has to see first where the press was, or it closes the menu
    });
    doc.addEventListener("input", (ev) => { if (ev.target.dataset?.addServerAddress) now.typed = ev.target.value; });
    doc.addEventListener("submit", (ev) => {
      if (!ev.target.closest?.("[data-add-server-form]")) return;
      ev.preventDefault();
      add();
    });
    doc.addEventListener("keydown", (ev) => { // only the form closes, not the menu
      if (ev.key !== "Escape" || !ev.target.dataset?.addServerAddress) return;
      ev.stopPropagation();
      acts.close();
    }, true);
  }

  /** The menu is opened again: what was said the last time has been read. */
  const told = () => { now.done = ""; };

  return { wire, add, acts, told };
}

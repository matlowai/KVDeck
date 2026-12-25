/**
 * What models get to see: the switches of the person, for the settings of both pages. Names and sentences come from the server (`kvlink/switches.py`).
 */
import { escapeHtml } from "./utils.js";

const SAID_BY = {
  everywhere: "Your choice for all projects.",
  project: "Your choice for this project.",
  folder: "This project's folder asks for it.",
  damaged: "Your settings cannot be read.",
};

function rowHtml(s) {
  const button = (where, text) => `<button type="button" class="btn btn-secondary btn-xs" data-sw="${s.key}" data-where="${where}">${text}</button>`;
  const more = [
    s.project !== null && s.project !== s.everywhere ? button("everywhere", "Use for all projects") : "",
    s.project !== null ? button("project", "Undo my choice") : "",
    s.from === "everywhere" ? button("none", "Undo my choice for all projects") : "",
  ].join(" ");
  return `
    <div class="setting-row">
      <div>
        <label class="setting-row-title" for="sw-${s.key}">${escapeHtml(s.says)}</label>
        <div class="setting-row-desc">${escapeHtml(s.off)}${SAID_BY[s.from] ? ` <em>${SAID_BY[s.from]}</em>` : ""}</div>
        ${more.trim() && `<div class="setting-row-desc">${more}</div>`}
      </div>
      <input id="sw-${s.key}" type="checkbox"${s.on ? " checked" : ""} />
    </div>`;
}

/** `request(path, {method, body})` speaks with the server as the person. */
export async function renderSwitches(host, request, say) {
  const show = (now) => {
    if (!now.switches?.length) return;
    host.innerHTML = `<div class="subcard-title"><span>What models get to see</span></div>
      ${now.damage ? `<div class="setting-row-desc">${escapeHtml(now.damage)} <button type="button" class="btn btn-secondary btn-xs" data-sw="">Begin anew</button></div>` : ""}
      ${now.switches.map(rowHtml).join("")}`;
    host.hidden = false;
    const turn = async (key, ...changes) => {
      try {
        for (const body of changes) now = await request("/api/studio/switches", { method: "POST", body: { key, ...body } });
        show(now);
        host.querySelector(`#sw-${key}`)?.focus();
      } catch (err) {
        show(now);
        say(`Not saved: ${err.message}`, true);
      }
    };
    for (const s of now.switches) {
      host.querySelector(`#sw-${s.key}`).addEventListener("change", (ev) => turn(s.key, { on: ev.target.checked, where: "project" }));
    }
    for (const b of host.querySelectorAll("[data-sw]")) {
      const s = now.switches.find((x) => x.key === b.dataset.sw);
      const forget = { on: null, where: b.dataset.where === "none" ? "everywhere" : "project" };
      b.addEventListener("click", () => {
        if (!s) return turn("", { anew: true });
        // one choice, not two that say the same
        return b.dataset.where === "everywhere" ? turn(s.key, { on: s.on, where: "everywhere" }, forget) : turn(s.key, forget);
      });
    }
  };
  try {
    show(await request("/api/studio/switches"));
  } catch {
    // without an answer the card stays hidden
  }
}

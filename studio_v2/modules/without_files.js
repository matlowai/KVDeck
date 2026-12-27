/**
 * Under an answer: "Without 9 of 64 loaded files". They had to leave a full graphics card before the question went out.
 * A press shows which ones, and a button loads them again. Both pages use this, for answers just given and for old ones.
 */
const kept = new Map(); // key of the answer -> {open, said}: the page draws its answers anew all the time

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

/** Files that a command of the coding agent changed in this run and that are not loaded for that, for the same kind of line. `bricks`: what is loaded now. */
export function changedByCommand(receipt, bricks = []) {
  const named = (receipt?.tool_events || []).flatMap((e) => e.not_loaded || []);
  if (!named.length) return null;
  const here = new Set(bricks.flatMap((b) => [b.file, ...(b.members || [])]));
  const files = [...new Set(named)].filter((f) => !here.has(f));
  return files.length ? { files, fresh: true, text: files.length === 1 ? "1 file changed by the command, not loaded" : `${files.length} files changed by the command, not loaded` } : null;
}

/** `without`: from the receipt of the answer, {files, of, text, why}, `why: "length"` if not the card but the model's length was the reason; or from `changedByCommand`. `key`: names the answer in this page. */
export function withoutHtml(without, key) {
  const files = without?.files || [];
  if (!files.length) return "";
  if (without.fresh) key = `${key} changed`;
  const { open, said } = kept.get(String(key)) || {};
  const one = files.length === 1;
  return `<details class="msg-without" data-without="${esc(key)}"${without.fresh ? " data-fresh" : ""}${open ? " open" : ""}>
    <summary>${esc(without.text)}</summary>
    <p>${without.why === "length"
      ? `The question would have been too long for the model with ${one ? "it. It is" : "them. They are"} still loaded. Name ${one ? "it" : "one"} in your question to have it in front of the model.`
      : without.fresh
      ? `A command loads only what it names, and what was loaded before. The model can still read ${one ? "this one" : "the others"} when it needs ${one ? "it" : "them"}.`
      : `The graphics card had no room for ${one ? "it" : "them"}. A question that names ${one ? "it" : "one of them"} loads it again by itself.`}</p>
    <ul>${files.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>
    ${without.why === "length" ? "" : `<p>${said ? "" : `<button type="button" class="btn btn-secondary btn-sm">Load ${one ? "it" : `all ${files.length}`}${without.fresh ? "" : " again"}</button> `}<span role="status">${
      esc(said || "If there is no room for everything, files you have not used for a while leave instead.")}</span></p>`}
  </details>`;
}

/** Once for each place that shows answers. `loadAgain(files, fresh)` asks KVDeck and gives {ok, text, error}. */
export function wireWithout(host, loadAgain) {
  const of = (el) => el.closest?.("[data-without]");
  const keep = (box, more) => kept.set(box.dataset.without, { ...kept.get(box.dataset.without), ...more });
  host.addEventListener("toggle", (ev) => {
    const box = of(ev.target);
    if (box) keep(box, { open: box.open });
  }, true); // this event does not rise by itself
  host.addEventListener("click", async (ev) => {
    const box = of(ev.target);
    const button = box && ev.target.closest("button");
    if (!button) return;
    button.disabled = true;
    const files = [...box.querySelectorAll("li")].map((li) => li.textContent);
    let said = "";
    let trouble = "";
    try {
      const res = await loadAgain(files, "fresh" in box.dataset);
      if (res?.ok) said = res.text;
      else trouble = res?.error;
    } catch (err) {
      trouble = err?.message;
    }
    if (said) keep(box, { said });
    // The page may have drawn this answer anew meanwhile.
    for (const now of host.querySelectorAll("[data-without]")) {
      if (now.dataset.without !== box.dataset.without) continue;
      now.querySelector('[role="status"]').textContent = said || `Not loaded: ${trouble || "KVDeck did not answer"}`;
      if (said) now.querySelector("button")?.remove();
      else if (now.querySelector("button")) now.querySelector("button").disabled = false;
    }
  });
}

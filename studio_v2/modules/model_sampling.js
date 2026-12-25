/** Temperature, top_p and top_k. They belong to one model: each says whose number it is, and a change is saved at once. */
import { requestJson } from "./api_client.js";
import { escapeHtml } from "./utils.js";

const WHOSE = { yours: ["yours", "pill-amber"], maker: ["the maker's", "pill-emerald"], server: ["the server's own", ""] };

export async function renderModelSampling(host, showToast, choice = "") {
  if (!host) return;
  let s;
  try {
    s = (await requestJson(`/api/studio/config${choice ? `?answer_with=${encodeURIComponent(choice)}` : ""}`)).sampling;
  } catch (err) {
    if (choice) return renderModelSampling(host, showToast);
    return; // without the settings the row stays hidden
  }
  if (!s) return;
  const off = s.model ? "" : " disabled";
  const rows = s.rows
    .map((r) => {
      const [whose, pill] = WHOSE[r.source] || [r.source, ""];
      const back = r.maker === null ? "Back to the server's own" : `Back to the maker's (${r.maker})`;
      return `
        <div class="sampling-row">
          <label for="set-sampling-${r.key}"><code>${r.key}</code></label>
          <input type="number" step="any" min="0" id="set-sampling-${r.key}" class="input input-sm" data-key="${r.key}" value="${escapeHtml(String(r.value ?? ""))}" placeholder="not sent"${off} />
          <span class="pill ${pill}">${whose}</span>
          ${r.source === "yours" ? `<button type="button" class="btn btn-secondary btn-sm" data-back="${r.key}">${escapeHtml(back)}</button>` : ""}
          ${r.left_out ? `<div class="setting-row-desc sampling-wide">${escapeHtml(r.left_out)}</div>` : ""}
        </div>`;
    })
    .join("");
  const never = Object.entries(s.never_sent || {})
    .map(([key, value]) => `
      <div class="sampling-row">
        <div class="setting-row-desc sampling-wide">You had ${escapeHtml(key)} ${escapeHtml(String(value))} stored. It was never sent to a model, and it still is not.</div>
        <button type="button" class="btn btn-secondary btn-sm" data-use="${escapeHtml(key)}"${off}>Use it for this model</button>
        <button type="button" class="btn btn-secondary btn-sm" data-back="${escapeHtml(key)}"${off}>Forget it</button>
      </div>`)
    .join("");
  const others = Object.entries(s.other_models || {})
    .map(([model, v]) => `${model} (${Object.entries(v).map(([k, x]) => `${k} ${x}`).join(", ")})`)
    .join("; ");
  host.innerHTML = `
    <div class="subcard-title"><span>Temperature, top_p and top_k</span></div>
    ${s.connected?.length ? `
      <select class="select select-sm" aria-label="Model these settings are for">
        <option value="">The model behind Studio</option>
        ${s.connected.map((c) => `<option value="${escapeHtml(c.choice)}"${c.choice === s.choice ? " selected" : ""}>${escapeHtml(c.name)}</option>`).join("")}
      </select>` : ""}
    <div class="setting-row-desc">${s.model ? `For <strong>${escapeHtml(s.model)}</strong>. The maker's numbers, unless you set your own.` : "No model answers right now, so there is nothing to set."}</div>
    ${rows}
    ${s.notes.map((n) => `<div class="setting-row-desc">${escapeHtml(n)}</div>`).join("")}
    ${never}
    <div class="setting-row-desc">Voice answers and Pi, the outside coding agent, do not use your values.</div>
    ${others ? `<div class="setting-row-desc">Yours for other models: ${escapeHtml(others)}</div>` : ""}`;
  host.hidden = false;

  const save = async (key, value) => {
    try {
      await requestJson("/api/studio/config", { method: "POST", body: { [key]: value, sampling_model: s.model } });
    } catch (err) {
      showToast(`Not saved: ${err.message}`, true);
    }
    await renderModelSampling(host, showToast, s.choice);
    host.querySelector(`[data-key="${key}"]`)?.focus();
  };
  host.querySelector("select")?.addEventListener("change", (ev) => renderModelSampling(host, showToast, ev.target.value));
  host.querySelectorAll("[data-key]").forEach((input) =>
    input.addEventListener("change", () => save(input.dataset.key, input.value === "" ? null : Number(input.value))));
  host.querySelectorAll("[data-back]").forEach((b) => b.addEventListener("click", () => save(b.dataset.back, null)));
  host.querySelectorAll("[data-use]").forEach((b) => b.addEventListener("click", () => save(b.dataset.use, s.never_sent[b.dataset.use])));
}

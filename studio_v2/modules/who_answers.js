/**
 * Which model answers in a conversation: the local one, or a connected Claude, Gemini, OpenAI or OpenRouter model.
 *
 * The page sends the choice that it shows with every question, so what stands at the box is what answers. The server keeps it with
 * the conversation, and with every answer who gave it.
 */
import { addServerHtml, takeOffHtml } from "./add_server.js";
import { canLoad, questionHtml, unloadHtml } from "./load_model.js";
import { freeModelsHtml, modelLine } from "./openrouter_catalog_ui.js";
import { escapeHtml, fmtNum } from "./utils.js";

function threadOf(state) {
  const st = state.studioState;
  return st?.threads?.find((t) => t.id === st.activeThreadId) || null;
}

/** `provider:model`, or empty for the local model. A private draft has no conversation on the server, so the page keeps it. */
export function choiceOf(state) {
  return (state.privateDraft ? state.draftAnswerWith : threadOf(state)?.answer_with) || "";
}

const modelIn = (choice) => choice.slice(choice.indexOf(":") + 1);
const connected = (state) => state.cloudProviders?.answerers || [];

/** The cloud model that answers here; null for the local one. Without `address` it is chosen, but not connected (any more). */
export function chosenModel(state) {
  const choice = choiceOf(state);
  if (!choice) return null;
  return connected(state).find((a) => a.choice === choice)
    || { ...connected(state).find((a) => a.choice.split(":")[0] === choice.split(":")[0]), choice, model: modelIn(choice) };
}

export function modelLabel(state) {
  const choice = choiceOf(state);
  return choice && modelIn(choice);
}

const row = (choice, title, sub, active, pill = "Answers") => `
  <button type="button" class="backbone-row${active ? " is-active" : ""}" title="${escapeHtml(`${title} ${sub}`.trim())}" data-answer-with="${escapeHtml(choice)}" aria-pressed="${active}">
    <div class="backbone-row-main">
      <div class="backbone-row-title">${escapeHtml(title)}</div>
      ${sub ? `<div class="backbone-row-sub">${escapeHtml(sub)}</div>` : ""}
    </div>
    ${active ? `<span class="status-pill st-applied">${pill}</span>` : ""}
  </button>`;

const day = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", { day: "numeric", month: "long", year: "numeric" });
const about = (m) => [m.name === m.model ? "" : m.model, modelLine(m), m.ends ? `Ends ${day(m.ends)}` : m.ending ? "Will end" : ""].filter(Boolean).join(" · ");

/** What is known of a name that the service does not list. */
function unlisted(a, model) {
  if (!a.asked_at) return "";
  if (a.left_out?.includes(model)) return `In the list of ${a.name}, but by its name not for a chat`;
  return `Not in the list of ${a.name} (any more).${a.gone?.[model] ? ` Named in its place: ${a.gone[model]}` : ""}`;
}

/** A row of OpenRouter with its star. In the list of all models the switch "Free only" looks at `data-free`. */
const marked = (a, m, html) => {
  const on = a.marked.includes(m.model), what = `Keep ${m.name || m.model} in sight here`;
  return `<div class="who-row"${m.free ? " data-free" : ""}>${html}<button type="button" class="btn btn-ghost btn-xs" data-who-mark="${escapeHtml(m.model)}" aria-pressed="${on}" aria-label="${escapeHtml(what)}" title="${escapeHtml(what)}">${on ? "★" : "☆"}</button></div>`;
};

/** The part of one connected service: the newest of each line, and the rest behind a button. `few`: how many at once.
 *  Of OpenRouter's hundreds of models only those are in sight that the person has marked or used last. */
function serviceHtml(state, a, choice, few) {
  const pid = a.choice.split(":")[0];
  const all = a.models || [{ choice: a.choice, model: a.model, name: a.model, first: true }];
  const star = (m, html) => (a.marked ? marked(a, m, html) : html);
  const rowOf = (m) => star(m, row(m.choice, m.name, about(m), m.choice === choice));
  const shown = all.filter((m) => m.first).slice(0, few);
  let rest = all.filter((m) => !shown.includes(m)).sort((x, y) => x.rank - y.rank);
  if (rest.length === 1 && !a.marked) shown.push(...rest.splice(0));
  // The model of this conversation, and one that is saved in the settings, are always in sight.
  const kept = [...(a.marked || []), ...(a.last_used || []).slice(0, few)].map((m) => `${pid}:${m}`);
  const own = [...new Set([choice.startsWith(`${pid}:`) ? choice : "", a.model ? `${pid}:${a.model}` : "", ...kept])].filter((c) => c && !shown.some((m) => m.choice === c));
  const ownRows = own.map((c) => {
    const listed = rest.find((m) => m.choice === c);
    rest = rest.filter((m) => m !== listed);
    return listed ? rowOf(listed) : star({ model: modelIn(c) }, row(c, modelIn(c), all.some((m) => m.also === modelIn(c)) ? "" : unlisted(a, modelIn(c)), c === choice));
  });
  const when = a.asked_at ? new Date(a.asked_at * 1000).toLocaleString("en-US", { dateStyle: "medium", timeStyle: "short" }) : "";
  const said = a.trouble ? `${a.trouble}. ${when ? `This list is from ${when}.` : all.length ? "Its models could not be listed; this is a name that KVDeck knew before." : "Enter a model in the settings."}`
    : !when && state.askingModels ? `Asking ${a.name} for its models…` : "";
  const menu = state.whoMenu?.[pid] || {};
  const label = own.length || shown.length ? `More (${rest.length})` : `Choose from ${rest.length} models`;
  const free = a.marked && all.some((m) => m.free);
  const freeInSight = free && all.some((m) => m.free && own.includes(m.choice));
  return `
    <div class="popover-section who-service" data-who="${escapeHtml(pid)}">
      <div class="popover-label-row"><span class="popover-label">${escapeHtml(a.name)}</span><span class="muted-xs">${a.away ? "Text leaves this computer" : escapeHtml(a.address || "")}</span></div>
      ${said ? `<div class="muted-xs who-said" role="status">${escapeHtml(said)}</div>` : ""}
      <div class="backbone-list">${ownRows.join("")}${shown.map(rowOf).join("")}</div>
      ${free ? `<div class="muted-xs who-said" data-who-free${freeInSight ? ' data-always="1"' : menu.open ? "" : " hidden"}>${freeModelsHtml}</div>` : ""}
      ${rest.length ? `<div class="who-rest"${menu.open ? "" : " hidden"}>
        ${rest.length > 8 ? `<input type="search" class="input input-sm" data-who-find="${escapeHtml(pid)}" value="${escapeHtml(menu.find || "")}" placeholder="Search ${rest.length} models" aria-label="Search models of ${escapeHtml(a.name)}" autocomplete="off" />` : ""}
        ${free ? `<button type="button" class="chip-btn${a.free_only ? " is-active" : ""}" data-who-free-only="${escapeHtml(pid)}" aria-pressed="${Boolean(a.free_only)}">Free only</button>` : ""}
        <div class="backbone-list">${rest.map(rowOf).join("")}</div>
        <div class="muted-xs" data-who-none hidden>No model fits.</div>
      </div>
      <button type="button" class="btn btn-ghost btn-xs" data-who-more="${escapeHtml(pid)}" data-label="${label}" aria-expanded="${Boolean(menu.open)}">${menu.open ? "Fewer" : label}</button>` : ""}
    </div>`;
}

const short = (model) => String(model || "").split("/").pop();

/** What is known of a local model, in plain words. The terminal says the same (`servers.about`). */
export function aboutLocal(b) {
  if (b.state === "loads") return "Is being loaded";
  if (canLoad(b)) return "Can be loaded";
  if (b.state === "off") return "Off";
  const size = b.context_window ? `takes ${fmtNum(b.context_window)} tokens` : "";
  const files = b.stores ? "files are stored" : b.stores === false ? "files go along as text" : "";
  return [b.state === "not_asked" ? "Not asked yet" : b.missing ? "Runs, but does not have this model" : "Runs", files, size].filter(Boolean).join(", ");
}

/** The local models: those of the servers on this computer and of the person's own list. One press changes to it. */
function localSectionHtml(state, choice) {
  const { available_backbones: all = [], active = {}, change, servers_trouble: trouble } = state.topology.brain;
  const rows = all.map((b) => {
    const now = b.id === active.id, answers = now && !choice, off = b.state === "off";
    const title = now && active.model_known === false ? "No answer" : short(b.model_id) || b.name || "Model not known yet";
    const where = [title === b.name ? "" : b.name, String(b.backend_url || "").replace(/^https?:\/\//, "")].filter(Boolean).join(", ");
    const pill = change && change.id === b.id ? "Next" : answers ? (off || b.state === "loads" ? "Chosen" : "Answers") : "";
    const beside = unloadHtml(b) || takeOffHtml(b, all, active), html = `
  <button type="button" class="backbone-row${answers ? " is-active" : ""}" title="${escapeHtml(b.model_id || "")}" data-local-model="${escapeHtml(b.id)}" aria-pressed="${answers}">
    <span class="status-dot ${off ? "dot-idle" : b.state === "runs" ? "dot-live" : "dot-warn"}" aria-hidden="true"></span>
    <div class="backbone-row-main">
      <div class="backbone-row-title">${escapeHtml(title)}</div>
      <div class="backbone-row-sub">${escapeHtml(where)}</div>
      <div class="backbone-row-sub">${escapeHtml(aboutLocal(b))}</div>
    </div>
    ${pill ? `<span class="status-pill st-applied">${pill}</span>` : ""}
  </button>`;
    return (beside ? `<div class="who-row">${html}${beside}</div>` : html) + questionHtml(state, b);
  });
  const waits = change ? `
      <div class="muted-xs who-said" role="status">${escapeHtml(short(change.model_id))} answers as soon as this has ended: ${escapeHtml(change.waits_for || "the work of now")}.</div>
      <div class="popover-row">
        <button type="button" class="btn btn-secondary btn-xs" data-local-change="stop">Stop it now</button>
        <button type="button" class="btn btn-ghost btn-xs" data-local-change="keep">Keep ${escapeHtml(short(active.model_id))}</button>
      </div>` : "";
  const none = all.some((b) => b.state === "runs" || b.state === "loads") ? "" : all.some(canLoad) ? `<div class="muted-xs">No local model runs now. Choose one that can be loaded.</div>` : `<div class="muted-xs">No model server answers. Start one on this computer, for example Ollama or llama-server, and look again. Or add one that runs elsewhere in your network.</div>`;
  return `
    <div class="popover-section">
      <div class="popover-label-row"><span class="popover-label">Local models</span><button type="button" class="btn btn-ghost btn-xs" data-pop-probe="1">Look again</button></div>
      <div class="backbone-list">${rows.join("")}</div>${waits}
      ${none}
      ${trouble ? `<div class="muted-xs" role="alert">${escapeHtml(trouble)}</div>` : ""}
      ${addServerHtml(state)}
    </div>`;
}

/** The first part of the menu at the model's name. */
export function whoSectionHtml(state, localModel) {
  const choice = choiceOf(state), chosen = chosenModel(state), isIts = (a) => a.choice.split(":")[0] === choice.split(":")[0];
  const services = [...connected(state)].sort((x, y) => isIts(y) - isIts(x)); // the one that answers here is in sight at once
  const lost = chosen && !services.some(isIts);
  const off = state.topology?.brain?.active?.status === "offline";
  const listed = state.topology?.brain?.available_backbones?.length;
  return `
    <div class="popover-section">
      <div class="popover-label">Who answers in this conversation</div>
      <div class="backbone-list">${listed ? "" : row("", "Local model", localModel, !choice, off ? "Chosen" : "Answers")}${lost ? row(choice, chosen.model, "Not connected", true) : ""}</div>
    </div>
    ${listed ? localSectionHtml(state, choice) : ""}
    ${services.map((a) => serviceHtml(state, a, choice, services.length === 1 ? 5 : 3)).join("")}
    <button type="button" class="btn btn-ghost btn-xs" data-connect-cloud="1">${services.length ? "Accounts…" : "Connect a cloud account…"}</button>`;
}

/** Every connected service is asked for its models if its kept list is old. The page already shows what is kept, and goes on if this fails. */
export async function askServices(state, ask) {
  if (!state.cloudProviders?.enable_cloud_models) return state.cloudProviders;
  state.askingModels = true;
  try {
    state.cloudProviders = await ask();
  } catch {
    // each service's own trouble is in the answer; here KVDeck itself did not answer
  } finally {
    state.askingModels = false;
  }
  return state.cloudProviders;
}

/** "More" and the search work on what is there, so the menu stays where it is and the keyboard stays open.
 *  `save` keeps a star or the switch "Free only" on the server. */
export function bindWho(el, state, save = async () => {}) {
  const menu = (pid) => ((state.whoMenu ||= {})[pid] ||= {});
  const find = (rest) => {
    const input = rest.querySelector("[data-who-find]"), freeOnly = rest.querySelector('[data-who-free-only][aria-pressed="true"]');
    const words = (input?.value || "").toLowerCase().split(/\s+/).filter(Boolean);
    if (input) menu(input.dataset.whoFind).find = input.value;
    let seen = 0;
    rest.querySelectorAll("[data-answer-with]").forEach((r) => {
      const all = r.closest(".who-row") || r;
      all.hidden = !words.every((w) => r.textContent.toLowerCase().includes(w)) || Boolean(freeOnly && !("free" in all.dataset));
      seen += !all.hidden;
    });
    rest.querySelector("[data-who-none]").hidden = seen > 0;
  };
  el.querySelectorAll(".who-rest").forEach((rest) => { rest.querySelector("[data-who-find]")?.addEventListener("input", () => find(rest)); find(rest); });
  const pressed = (btn) => { btn.setAttribute("aria-pressed", String(btn.getAttribute("aria-pressed") !== "true")); return btn.getAttribute("aria-pressed") === "true"; };
  el.querySelectorAll("[data-who-free-only]").forEach((btn) => btn.addEventListener("click", () => {
    const on = pressed(btn);
    btn.classList.toggle("is-active", on);
    find(btn.closest(".who-rest"));
    save({ provider: btn.dataset.whoFreeOnly, free_only: on });
  }));
  el.querySelectorAll("[data-who-mark]").forEach((btn) => btn.addEventListener("click", () => {
    const on = pressed(btn);
    btn.textContent = on ? "★" : "☆";
    save({ provider: "openrouter", mark: btn.dataset.whoMark, marked: on });
  }));
  el.querySelectorAll("[data-who-more]").forEach((btn) => btn.addEventListener("click", () => {
    const m = menu(btn.dataset.whoMore);
    m.open = !m.open;
    btn.previousElementSibling.hidden = !m.open;
    const note = btn.parentElement.querySelector("[data-who-free]");
    if (note && !note.dataset.always) note.hidden = !m.open;
    btn.textContent = m.open ? "Fewer" : btn.dataset.label;
    btn.setAttribute("aria-expanded", String(m.open));
  }));
}

/** The rest of a model field in the settings. Empty is fine: the person chooses in the menu, and where there is none the first listed answers. */
export function modelField(cloud, pid) {
  const { models = [], asked_at: asked } = (cloud.answerers || []).find((a) => a.choice.startsWith(`${pid}:`)) || {};
  const hint = asked && models[0] ? `Model (empty: ${models[0].model})` : "Model (empty: the newest listed)";
  return `list="cloud-models-${pid}" aria-label="Model where there is no menu" placeholder="${escapeHtml(hint)}" />
    <datalist id="cloud-models-${pid}">${models.map((m) => `<option value="${escapeHtml(m.model)}">${escapeHtml(m.name)}</option>`).join("")}</datalist>`;
}

/** What leaves the computer: once for a project, until the person has read it. A note, not a question. */
export function noteHtml(state) {
  const a = chosenModel(state);
  if (!a?.away || state.studioState?.cloudTold) return "";
  return `
    <span>${escapeHtml(a.name)} answers here now. Your questions, this conversation, the loaded files and files that ${escapeHtml(a.name)} opens
    itself leave this computer and go to ${escapeHtml(a.address)}${a.marked ? ", and from there to whoever runs the model" : ""}. Hidden files never go.</span>
    <div class="popover-row">
      <button type="button" class="btn btn-secondary btn-xs" data-cloud-told="1">Got it</button>
      <button type="button" class="btn btn-ghost btn-xs" data-answer-with="">Use the local model</button>
    </div>`;
}

/** Who gave an answer, and what it took. `mixed`: see `isMixed`; else there is nothing to tell apart. */
export function answeredLine(turn, mixed) {
  const look = turn.receipt?.second_look;
  const r = (look?.shown ? look.receipt : turn.receipt) || {};
  const by = r.answered_by;
  if (!by) return mixed && turn.receipt ? ["Local model", r.model_id].filter(Boolean).join(" · ") : "";
  const parts = [by.name, by.model];
  if (by.usage) {
    const cached = by.usage.from_cache ? ` (${fmtNum(by.usage.from_cache)} from its cache)` : "";
    parts.push(`${fmtNum(by.usage.in)} tokens in${cached}, ${fmtNum(by.usage.out)} out`);
  }
  if (by.cut_off) parts.push("stops here: the longest answer this model gives");
  if (by.left_out?.length) parts.push(`too long to send: ${by.left_out.join(", ")}`);
  return parts.join(" · ");
}

/** Whether it has to be said who gave an answer: a cloud model answers here or has done so, or two local ones have. */
export const isMixed = (state) => Boolean(choiceOf(state)) || new Set(state.chatTurns.map((t) => !t.receipt?.answered_by && t.receipt?.model_id).filter(Boolean)).size > 1 || state.chatTurns.some((t) => t.receipt?.answered_by || t.receipt?.second_look?.receipt?.answered_by || t.swipes?.some((s) => s.receipt?.answered_by));

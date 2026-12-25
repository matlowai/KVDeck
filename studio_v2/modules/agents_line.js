/**
 * The agents of the person's own (Claude Code, Codex, ...) that use this Studio: who is there, what each may do, and what it has left.
 * An agent is no choice among those who answer here: it asks, and gets the answers in its own window.
 *
 * Only a press by the person changes what an agent may do. A press that a script makes does not count (`isTrusted`).
 */
import { escapeHtml } from "./utils.js";

export const CHOICES = [
  ["asks", "Asks me", "It reads, loads files and asks the local model by itself. For anything else it asks you, here on the page."],
  ["session", "Yes for this session", "No more questions until the agent or KVDeck ends, also for writing, commands, your accounts, Undo, and deleting a conversation. KVDeck's Undo brings back what it can. It still asks before a command whose words show that it sends your work away or touches hidden files. It does not look into scripts."],
  ["me", "Acts as me, only this session", "It may do everything here that you may, without a question, also what cannot be undone, such as what a command sends away. Until you take it back: a session that you open again still has it, and until then it is listed here."],
  ["every", "Acts as me, also its new sessions", "The same for every session of this agent that you start in this project, now and later, until you take it back. Any other choice here ends it for all of them at once. A session that another agent has started still asks you, if KVDeck can see that. It cannot always see it."],
];
/** For every session only where a new one would be known again. */
const choicesFor = (a) => CHOICES.filter(([value]) => value !== "every" || a.can_every);
const chosen = (a) => (a.every ? "every" : a.trust || "asks");

export function ago(at, now = Date.now() / 1000) {
  const s = Math.max(0, now - at);
  return s < 60 ? "just now" : s < 3600 ? `${Math.floor(s / 60)} min ago` : s < 86400 ? `${Math.floor(s / 3600)} h ago` : `${Math.floor(s / 86400)} days ago`;
}

const button = (what, id, label) => `<button type="button" class="btn btn-secondary btn-xs" data-agent-do="${what}" data-agent="${escapeHtml(id)}">${label}</button>`;

function rights(a) {
  if (a.trust && a.trust !== "asks") return button("take_back", a.id, "Take back");
  return `<select class="agents-line-choice" data-agent-choice="${escapeHtml(a.id)}" aria-label="What ${escapeHtml(a.name)} may do">${
    choicesFor(a).map(([value, label]) => `<option value="${value}"${value === "asks" ? " selected" : ""}>${label}</option>`).join("")}</select>`;
}

export function agentsLineHtml(st, now) {
  const { here: all = [], threads = {}, left = [], asked_above: above = [], not_done: notDone = [], yes_for_run: standing = [] } = st?.pilots || {};
  const open = st?.activeThreadId, asker = threads[open], lines = [];
  const shown = all.filter((a, i) => i < 2 || (a.trust && a.trust !== "asks"));
  for (const a of shown) {
    const go = a.thread && a.thread !== open ? ` <button type="button" class="btn btn-ghost btn-xs" data-agent-thread="${escapeHtml(a.thread)}">Its questions</button>` : "";
    const how = a.every ? "<strong>acts as you</strong>, also in new sessions" : a.trust === "me" ? "<strong>acts as you</strong>" : a.trust === "session" ? "has your yes for this session" : a.by_agent ? "was started by an agent and asks you" : a.outside ? "works in another folder and asks you" : "is connected";
    lines.push([a.trust === "me" ? "is-me" : "", `<span>${escapeHtml(a.name)} ${how} · ${a.at ? `last active ${ago(a.at, now)}` : "nothing asked yet"}</span>${rights(a)}${go}`]);
  }
  if (all.length > shown.length) lines.push(["", `<span>${all.length - shown.length} more agents are connected.</span>${button("more", "", "Show")}`]);
  for (const w of above) lines.push(["", `<span>${escapeHtml(w.title)}. ${escapeHtml(w.to)} is asked first.</span>${button("ask_me", w.id, "Let me decide")}`]);
  for (const h of standing) {
    const what = h.what.map((w) => ({ run_command: "commands", write: "files that it writes" })[w] || w).join(" and ");
    lines.push(["", `<span>${escapeHtml(h.name)} has your yes for ${escapeHtml(what)} in this run.</span>${button("ask_again", h.id, "Ask again")}`]);
  }
  for (const n of notDone) lines.push(["", `<span>${escapeHtml(n.text)}</span>${button("seen", n.id, "OK")}`]);
  for (const a of left) {
    const files = a.files === 1 ? "1 file that it loaded is" : `${a.files} files that it loaded are`;
    lines.push(["", `<span>${escapeHtml(a.name)} has left. ${files} still loaded.</span>${button("unload", a.id, "Unload")}${button("keep", a.id, "Keep")}`]);
  }
  if (asker) lines.push(["", `<span>Asked by ${escapeHtml(asker)}; the answers go to it.</span>`]);
  return lines.map(([cls, l]) => `<div class="agents-line-row ${cls}">${l}</div>`).join("");
}

const when = (at) => new Date(at * 1000).toLocaleString([], { dateStyle: "short", timeStyle: "short" });

/** `sure`: the deleted conversation whose "Delete for good" was pressed once. */
export function agentsSettingsHtml(st, sure = "") {
  const here = st?.pilots?.here || [];
  const every = (st?.pilots?.every || []).map((r) => `
    <p class="agents-settings-every"><span><strong>${escapeHtml(r.name)}</strong> ${r.one ? "will act as you again when you reopen a session that is closed now, in" : "acts as you in every session that you start in"} ${
      r.here ? "this project" : r.there ? `the project ${escapeHtml(r.folder)}` : `a folder that is not there any more, ${escapeHtml(r.folder)}`}, since ${new Date(r.since * 1000).toLocaleDateString()}.</span>${button("end_every", r.id, "Take back")}</p>`).join("");
  const why = (a) => (a.by_agent ? "Another agent has started this session." : a.outside ? "This session works in another folder than the project's." : "");
  const rows = here.map((a) => `
    <fieldset class="agents-settings-one">
      <legend>${escapeHtml(a.name)}</legend>
      ${why(a) ? `<p>${why(a)} What you choose here is for this session only.</p>` : ""}
      ${choicesFor(a).map(([value, label, what]) => `
        <label><input type="radio" name="agent-${escapeHtml(a.id)}" value="${value}" data-agent-choice="${escapeHtml(a.id)}"${chosen(a) === value ? " checked" : ""}>
        <span><strong>${label}</strong><br>${what}</span></label>`).join("")}
    </fieldset>`).join("");
  const aside = (st?.pilots?.aside || []).map((t) => `
    <p class="agents-settings-every"><span>\u201c${escapeHtml(t.title)}\u201d${t.first ? `, begins with \u201c${escapeHtml(t.first)}\u201d` : ""}${
      t.answers === undefined ? "" : t.answers === 1 ? ", 1 answer" : `, ${t.answers || "no"} answers`}${t.by ? `, deleted by ${escapeHtml(t.by)}` : ""}${t.at ? ` on ${when(t.at)}` : ""}.</span>${
      button("bring_back", t.id, "Bring back")}${button("delete_for_good", t.id, sure === t.id ? "Really delete?" : "Delete for good")}</p>`).join("");
  return `<h3>Your agents</h3>
    <p>Programs of your own that use this KVDeck, such as Claude Code or Codex. Helpers that KVDeck runs for an agent do not get what you choose for it.
    Helpers inside the agent's own session do: KVDeck cannot tell them apart from it.
    ${st?.pilots?.hides_keys === false ? "" : "The texts of your keys, also those in <code>.env</code>, are left out of all that KVDeck gives to an agent, but not those that are only letters or only digits. "}The record names the agent and the session for each thing it does.</p>
    ${st?.pilots?.hides_keys === false ? "<p><strong>The hiding of keys is switched off for this project.</strong> What KVDeck gives to an agent can hold the texts of your keys, also those in <code>.env</code>.</p>" : ""}
    ${every}
    ${rows || "<p>No agent is connected now.</p>"}
    ${aside && `<h4>Conversations that agents have deleted</h4><p>You can still bring them back. \u201cDelete for good\u201d takes a conversation out of KVDeck; its text stays in KVDeck's own log on this computer (<code>session_tree_*.jsonl</code>).</p>${aside}`}`;
}

/** Who loaded a file, if an agent or the model did, and why it is there whole or in part. */
export function loadedBy(st, brickId) {
  const who = st?.pilots?.loaded?.[brickId];
  const why = st?.pilots?.why?.[brickId];
  return who ? `loaded by ${who.map((w) => (w === "the person" ? "you" : w)).join(", ")}${why ? `; ${why}` : ""}` : "";
}

export function createAgentsLine({ state, onOpenThread, onMore = () => {}, send = async () => {}, say = () => {}, doc = globalThis.document }) {
  const el = doc.getElementById("agents-line");
  let clock = null, settings = null, sure = "";

  function put(host, html) {
    if (host.dataset.shown === html || host.querySelector("select:focus")) return; // an open list stays open
    const at = doc.activeElement;
    const was = host.contains(at) && [at.dataset.agentDo, at.dataset.agent, at.dataset.agentChoice, at.value];
    host.dataset.shown = html;
    host.innerHTML = html;
    if (was) [...host.querySelectorAll("button, input")].find((b) => [b.dataset.agentDo, b.dataset.agent, b.dataset.agentChoice, b.value].every((v, i) => v === was[i]))?.focus();
  }
  function render() {
    const html = agentsLineHtml(state.studioState);
    put(el, html);
    el.classList.toggle("is-hidden", !html);
    if (settings?.isConnected && settings.classList.contains("is-active")) put(settings, agentsSettingsHtml(state.studioState, sure));
    // A timer because "2 min ago" grows old by itself; only while an agent is connected.
    const on = Boolean(state.studioState?.pilots?.here?.length);
    if (on && !clock) clock = setInterval(render, 60_000);
    if (!on && clock) clock = clearInterval(clock) || null;
  }

  async function tell(body) {
    try {
      const now = await send(body);
      if (state.studioState && now?.here) state.studioState.pilots = now;
    } catch (err) {
      say(`That did not work: ${err.message}`, true);
    }
    for (const host of [el, settings]) if (host) host.dataset.shown = "";
    doc.activeElement?.matches?.("select[data-agent-choice]") && doc.activeElement.blur();
    render();
  }
  function onPress(ev) {
    const thread = ev.target.closest("[data-agent-thread]")?.dataset.agentThread;
    if (thread) return onOpenThread(thread);
    const { agentDo, agent } = ev.target.closest("[data-agent-do]")?.dataset || {};
    if (!agentDo) return undefined;
    if (agentDo === "delete_for_good" && sure !== agent) {
      sure = agent;
      return render();
    }
    if (agentDo === "delete_for_good" && ev.detail > 1) return undefined; // the second half of a double click is no answer
    sure = "";
    if (agentDo === "more") return onMore();
    if (agentDo === "take_back") return tell({ do: "choose", agent, choice: "asks" });
    return tell(agentDo === "ask_me" ? { do: "ask_me", question: agent } : { do: agentDo, agent });
  }
  function onChoice(ev) {
    const agent = ev.target.dataset?.agentChoice;
    if (!agent) return undefined;
    if (!ev.isTrusted) { // a script pressed: the line shows again what holds
      ev.target.closest("[data-shown]").dataset.shown = "";
      return render();
    }
    return tell({ do: "choose", agent, choice: ev.target.value });
  }
  function wire(host) {
    host.addEventListener("click", onPress);
    host.addEventListener("change", onChoice);
  }
  wire(el);

  return {
    render,
    renderSettings(host) {
      if (settings !== host) wire(settings = host);
      sure = ""; // the tab was opened
      put(host, agentsSettingsHtml(state.studioState));
    },
  };
}

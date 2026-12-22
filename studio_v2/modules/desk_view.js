/** The Desk's sorting rules and HTML. No page access and no network here, so it can be tested alone. */
import { escapeHtml } from "./utils.js";

const HOUR = 3600e3;
export const COLD_MS = 24 * HOUR;
export const ENDED_SHOWN = 40;
const HARNESS = new Map([["claude", "Claude"], ["codex", "Codex"], ["agy", "agy"], ["other", "Other"]]);
const THREAD_STATE = new Map([["moving", "Moving"], ["waiting", "Waiting"], ["parked", "Parked"], ["done", "Done"]]);
const AGENT_STATE = new Map([["working", "Working"], ["waiting", "Waiting"], ["idle", "Idle"], ["ended", "Ended"], ["unknown", "Unknown"]]);
const TONE = new Map([["moving", "go"], ["working", "go"], ["waiting", "wait"], ["cold", "cold"]]);

/** Session text is hostile: drop control and direction-changing characters, then escape. */
export function clean(value) {
  if (Array.isArray(value)) return value.map(clean).filter(Boolean).join(", ");
  if (value === null || value === undefined || typeof value === "object") return "";
  return String(value).replace(/[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u200e\u200f\u202a-\u202e\u2066-\u2069]/g, "").trim();
}
const cut = (value, max) => {
  const chars = [...clean(value)];
  return chars.length > max ? `${chars.slice(0, max).join("").trimEnd()}…` : chars.join("");
};
const esc = (value, max = 4000) => escapeHtml(cut(value, max));
/** Agents write Markdown. Drop its marks so the words read plainly. */
const plain = (value) => clean(value).replace(/\*\*([^*\n]+)\*\*/g, "$1").replace(/^#{1,6} +/gm, "").replace(/`([^`\n]+)`/g, "$1");
const prose = (value, max) => esc(plain(value), max);

/** A question seen in a terminal is the end of a long message: start at its last paragraph that asks something. */
export function askedPart(text) {
  const parts = plain(text).split(/\n\s*\n/).filter((x) => x.trim());
  let at = parts.length - 1;
  while (at > 0 && !parts[at].includes("?")) at -= 1;
  return parts.slice(parts[at]?.includes("?") ? at : -2).join("\n\n");
}
const list = (value) => (Array.isArray(value) ? value : []);
const rows = (value) => list(value).filter((x) => x && typeof x === "object" && clean(x.id));
const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const folderName = (path) => clean(path).split("/").filter(Boolean).pop() || "";

/** Times in the data are UTC. One without a zone would otherwise be read as local time. */
export function timeOf(value) {
  const s = clean(value);
  return s ? Date.parse(/T[\d:.]+$/.test(s) ? `${s}Z` : s) : NaN;
}
export function age(value, now) {
  const ms = now - timeOf(value);
  if (!Number.isFinite(ms)) return "";
  if (ms < 60e3) return "under a minute";
  if (ms < HOUR) return `${Math.floor(ms / 60e3)} min`;
  if (ms < 2 * COLD_MS) return `${Math.floor(ms / HOUR)} h`;
  return `${Math.floor(ms / COLD_MS)} days`;
}
const ago = (value, now) => (age(value, now) ? `${age(value, now)} ago` : "time unknown");
const oldest = (key) => (a, b) => (timeOf(a[key]) || 0) - (timeOf(b[key]) || 0);

export function isCold(thread, now) {
  return ["moving", "waiting"].includes(thread.state) && now - timeOf(thread.updated_utc) > COLD_MS;
}

export function sortThreads(threads, now) {
  const all = rows(threads);
  const rank = (t) => (isCold(t, now) ? 0 : t.state === "waiting" ? 1 : 2);
  const newest = (a, b) => oldest("updated_utc")(b, a);
  return {
    active: all.filter((t) => !["parked", "done"].includes(t.state))
      .sort((a, b) => rank(a) - rank(b) || (rank(a) < 2 ? oldest("updated_utc")(a, b) : newest(a, b))),
    parked: all.filter((t) => t.state === "parked").sort(newest),
    done: all.filter((t) => t.state === "done").sort(newest),
  };
}

/** Questions really asked come first, longest wait on top. Then those only seen in a terminal, newest on top: old ones are often left behind. */
export function openQuestions(questions) {
  return rows(questions).filter((q) => q.status === "open")
    .sort((a, b) => (a.source === "found") - (b.source === "found") || (a.source === "found" ? oldest("asked_utc")(b, a) : oldest("asked_utc")(a, b)));
}

/** Only a question asked through the Desk, and about direction, can be answered here. The server refuses the rest. */
export const canAnswer = (q) => q?.kind === "direction" && q.status === "open" && q.source === "asked";

export function summary(snap, now) {
  const open = openQuestions(snap.questions);
  const seen = open.filter((q) => q.source === "found").length;
  const { active } = sortThreads(snap.threads, now);
  const cold = active.filter((t) => isCold(t, now)).length;
  const count = (state) => active.filter((t) => t.state === state && !isCold(t, now)).length;
  const asked = open.length - seen;
  const parts = asked || !seen ? [asked ? `${plural(asked, "question")} for you` : "No questions for you"] : [];
  if (seen) parts.push(asked ? `${seen} more seen in terminals` : `${plural(seen, "question")} seen in terminals`);
  parts.push(`${plural(count("moving"), "thread")} moving`);
  if (count("waiting")) parts.push(`${count("waiting")} waiting`);
  if (cold) parts.push(`${cold} going cold`);
  return `${parts.join(", ")}.`;
}

/** Parents with their helpers. A helper whose parent is missing, or a loop, still gets a row. */
export function agentTree(agents, { harness = "", state = "" } = {}) {
  const all = rows(agents);
  const byId = new Map(all.map((a) => [a.id, a]));
  const kids = new Map();
  for (const a of all) {
    if (a.parent_id && a.parent_id !== a.id && byId.has(a.parent_id)) kids.set(a.parent_id, [...(kids.get(a.parent_id) || []), a]);
  }
  const fits = (a) => (!harness || a.harness === harness) && (!state || a.state === state);
  const newest = (a, b) => oldest("last_utc")(b, a);
  const live = [], ended = [], seen = new Set();
  const walk = (top) => {
    const found = [], stack = [[top, 0]];
    while (stack.length) {
      const [agent, depth] = stack.pop();
      if (seen.has(agent.id)) continue;
      seen.add(agent.id);
      found.push({ agent, depth, match: fits(agent) });
      for (const kid of (kids.get(agent.id) || []).sort(newest).reverse()) stack.push([kid, depth + 1]);
    }
    // Keep a row when it fits, or when a helper below it is kept.
    const keep = (wanted) => {
      const out = [];
      let need = -1;
      for (const row of [...found].reverse()) {
        const under = need > row.depth;
        if (wanted(row) || under) { out.unshift({ ...row, context: !wanted(row) }); need = row.depth; }
      }
      return out;
    };
    live.push(...keep((r) => r.match && r.agent.state !== "ended"));
    const gone = keep((r) => r.match && r.agent.state === "ended");
    ended.push(...gone);
  };
  const isTop = (a) => !a.parent_id || a.parent_id === a.id || !byId.has(a.parent_id);
  all.filter(isTop).sort(newest).forEach(walk);
  all.filter((a) => !seen.has(a.id)).forEach(walk);
  return { live, ended, total: all.length };
}

export function threadAgents(thread, agents) {
  const ids = new Set(list(thread.agent_ids));
  return rows(agents).filter((a) => ids.has(a.id) || a.thread_id === thread.id)
    .sort((a, b) => (a.state === "ended") - (b.state === "ended") || oldest("last_utc")(b, a));
}

export function omissionText(o) {
  return o && typeof o === "object" ? [o.source || o.path, o.reason || o.error].map(clean).filter(Boolean).join(": ") : clean(o);
}

/** #desk, or #desk/thread/<id>, #desk/agent/<id>, #desk/question/<id>. Null means another page. */
export function parseHash(hash) {
  const m = /^#desk(?:\/(thread|agent|question)\/([^/]+))?$/.exec(String(hash || ""));
  if (!m) return /^#desk(\/|$)/.test(String(hash || "")) ? { type: "", id: "" } : null;
  try {
    return { type: m[1] || "", id: m[2] ? decodeURIComponent(m[2]) : "" };
  } catch {
    return { type: "", id: "" };
  }
}
export const makeHash = ({ type, id } = {}) => (type && id ? `#desk/${type}/${encodeURIComponent(id)}` : "#desk");

/* ---------- HTML ---------- */

const badge = (tone, word) => `<span class="desk-state is-${tone}"><i aria-hidden="true"></i>${escapeHtml(word)}</span>`;
const threadBadge = (t, now) =>
  (isCold(t, now) ? `${badge("cold", "Going cold")} ` : "") + badge(TONE.get(t.state) || "rest", THREAD_STATE.get(t.state) || "State unknown");
const agentBadge = (a) => badge(TONE.get(a.state) || "rest", AGENT_STATE.get(a.state) || "Unknown");
/** A row says what kind of step it is; the exact command is in the side panel. */
function doingWords(doing) {
  const [, tool, rest] = /^(\w+): ([\s\S]*)$/.exec(clean(doing)) || [];
  const verb = { Read: "Reading", Edit: "Editing", Write: "Writing" }[tool];
  if (verb) return `${verb} ${/\.\w+$/.test(rest) ? folderName(rest) : "a file"}`;
  return ["Bash", "shell", "exec_command"].includes(tool) ? "Running a command" : plain(doing);
}
const harnessName = (a) => HARNESS.get(a.harness) || "Other";
const agentName = (a) => clean(a.title) || `Untitled ${harnessName(a)} session`;
const open = (place, type, id, label, cls = "desk-link") =>
  `<button type="button" class="${cls}" data-open="${type}" data-id="${escapeHtml(id)}" data-k="${escapeHtml(`${place}:open:${type}:${id}`)}">${label}</button>`;
const fact = (name, value, max = 4000) => (clean(value) ? `<div><dt>${name}</dt><dd>${esc(value, max)}</dd></div>` : "");
const fold = (key, isOpen, title, body) =>
  `<details class="desk-fold" data-fold="${key}"${isOpen ? " open" : ""}><summary data-k="fold:${key}">${title}</summary>${body}</details>`;
const askLine = (q, max) => esc(q.source === "found" ? askedPart(q.text) : plain(q.text), max) || "Question without text";
const find = (items, id) => (id ? rows(items).find((x) => x.id === id) : undefined);

function evidenceList(items) {
  return list(items).map((e) => (e && typeof e === "object" ? { label: clean(e.label), path: clean(e.path) } : { label: "", path: clean(e) }))
    .map((e) => ({ path: e.path, label: e.label || folderName(e.path) })).filter((e) => e.label);
}
function evidenceDetail(items) {
  const all = evidenceList(items);
  if (!all.length) return `<p class="desk-quiet">No evidence was linked.</p>`;
  return `<ul class="desk-evidence">${all.map(({ label, path }) => {
    const web = /^https?:\/\//i.test(path);
    return `<li><span>${esc(label, 200)}</span>${path ? `<code>${esc(path, 1000)}</code>${web
      ? `<a class="btn btn-sm" href="${escapeHtml(path)}" target="_blank" rel="noopener noreferrer">Open</a>`
      : `<button type="button" class="btn btn-sm" data-copy="${escapeHtml(path)}" aria-label="Copy path of ${esc(label, 200)}">Copy path</button>`}` : ""}</li>`;
  }).join("")}</ul>`;
}

function receiptCard(receipt, key, place) {
  const picked = receipt.option ? `<p><strong>${esc(receipt.option.label)}</strong>${clean(receipt.option.effect) ? `<br>${esc(receipt.option.effect)}` : ""}</p>` : "";
  return `<article class="desk-card desk-receipt" data-question="${escapeHtml(key)}">
    <p class="desk-meta">${badge("go", "Answer sent")}<span>${esc(receipt.at)}</span></p>
    <p class="desk-asked">${prose(receipt.question, 600)}</p>
    <div class="desk-sent"><span class="desk-label">Exactly what was sent</span>${picked}${receipt.text ? `<p class="desk-words">${escapeHtml(receipt.text)}</p>` : ""}</div>
    <p class="desk-quiet">This is direction, not permission. It does not allow a push, publish, delete, deploy or spending.</p>
    <button type="button" class="btn" data-dismiss="${escapeHtml(key)}" data-k="${escapeHtml(`${place}:dismiss:${key}`)}">Done</button></article>`;
}

function answerForm(q, draft, ui, place) {
  const id = escapeHtml(q.id), busy = ui.busy?.has(q.id), k = (what) => escapeHtml(`${place}:${what}:${q.id}`);
  const options = rows(q.options), picked = options.find((o) => o.id === draft?.option);
  const best = options.find((o) => o.id === q.recommended);
  const buttons = options.map((o) => `<button type="button" class="desk-option" data-pick="${escapeHtml(o.id)}" data-id="${id}"
      data-k="${escapeHtml(`${place}:pick:${q.id}:${o.id}`)}" aria-pressed="${o === picked}"${busy ? " disabled" : ""}>
      <span class="desk-option-name">${esc(o.label) || "Unnamed option"}${o === best ? `<em>Recommended</em>` : ""}</span>
      ${clean(o.effect) ? `<span>${esc(o.effect)}</span>` : ""}</button>`).join("");
  const advice = clean(q.why) || (clean(q.recommended) && !best)
    ? `<p class="desk-why"><strong>${best || clean(q.recommended) ? "Why this is recommended" : "Background"}:</strong> ${best ? "" : `${esc(q.recommended)} `}${esc(q.why)}</p>` : "";
  const changed = draft?.question && draft.question !== clean(q.text)
    ? `<p class="desk-warn">The question changed after you started writing. Read it again before you send.</p>` : "";
  const error = ui.errors?.get(q.id);
  return `${options.length ? `<div class="desk-options" role="group" aria-label="Choose an answer">${buttons}</div>` : ""}${advice}${changed}
    <label class="desk-label" for="${k("text")}">${options.length ? "Your own words (optional with a choice)" : "Your answer"}</label>
    <textarea id="${k("text")}" class="textarea desk-text" rows="2" maxlength="4000" data-draft="${id}" data-k="${k("text")}"${busy ? " readonly" : ""}>
${escapeHtml(draft?.text || "")}</textarea>
    ${error ? `<p class="desk-warn" role="alert">${esc(error)}</p>` : ""}
    <div class="desk-send"><button type="button" class="btn btn-primary" data-send="${id}" data-k="${k("send")}"${busy || !(picked || clean(draft?.text)) ? " disabled" : ""}>${busy ? "Sending…" : "Send answer"}</button>
    <span class="desk-quiet">Direction only, not permission.</span></div>`;
}

export function questionCard(q, snap, ui, place = "list") {
  const thread = find(snap.threads, q.thread_id), agent = find(snap.agents, q.agent_id), inPanel = place === "panel";
  const waited = age(q.asked_utc, ui.now);
  const found = q.source === "found", ask = found ? askedPart(q.text) : plain(q.text), limit = found || !inPanel ? 700 : 8000;
  const more = plain(q.text).length > ask.length || ask.length > limit;
  const links = evidenceList(q.evidence);
  const where = agent ? `${harnessName(agent)}, “${esc(agentName(agent), 120)}”${folderName(agent.folder) ? `, folder ${esc(folderName(agent.folder), 80)}` : ""}` : "";
  return `<article class="desk-card desk-question" data-question="${escapeHtml(q.id)}">
    <p class="desk-meta">${thread ? `<span>Thread: ${open(place, "thread", thread.id, esc(thread.title, 120) || "Untitled thread")}</span>` : "<span>No thread</span>"}
      ${agent ? `<span>Agent: ${open(place, "agent", agent.id, esc(agentName(agent), 80))}</span>` : "<span>Agent not in the list</span>"}
      <span>${waited ? `Waiting ${waited}` : "Waiting time unknown"}</span></p>
    ${q.source === "found" ? `<p class="desk-found">Seen in the terminal, may be incomplete</p>` : ""}
    <h3 class="desk-ask${ask.length > 220 ? " is-long" : ""}">${esc(ask, limit) || "The question has no text."}</h3>
    ${clean(q.blocks) ? `<p class="desk-blocks"><strong>Holds up:</strong> ${esc(q.blocks, 600)}</p>` : ""}
    ${canAnswer(q) ? answerForm(q, ui.drafts?.get(q.id), ui, place)
      : `${clean(q.why) ? `<p class="desk-why"><strong>Background:</strong> ${prose(q.why, 600)}</p>` : ""}<div class="desk-approval${q.kind === "direction" ? " is-plain" : ""}">
        <strong>${q.kind === "direction" ? "This was not asked through the Desk, so it cannot be answered here." : "This needs your permission, so it cannot be answered here."}</strong>
        <span>${where ? `Answer in the terminal: ${where}.` : "Answer in the terminal of the session that asked. The Desk could not find which one."}</span></div>`}
    ${!inPanel && links.length ? `<p class="desk-meta"><span>Evidence:</span>${links.slice(0, 4).map((e, i) =>
      open(`list-evidence-${i}`, "question", q.id, esc(e.label, 80))).join(" ")}${links.length > 4 ? `<span>and ${links.length - 4} more</span>` : ""}</p>` : ""}
    ${inPanel ? "" : `<p class="desk-more">${open("list-details", "question", q.id, more ? "Read the whole message" : "See the details")}</p>`}</article>`;
}

export function needsHtml(snap, ui) {
  const questions = openQuestions(snap.questions);
  const ids = new Set(questions.map((q) => q.id));
  const receipts = [...(ui.receipts || new Map())];
  const sent = receipts.map(([id, r]) => receiptCard(r, id, "list")).join("");
  const waiting = questions.filter((q) => !ui.receipts?.has(q.id));
  const left = [...(ui.drafts || new Map())].filter(([id, d]) => !id.startsWith(SAY) && !ids.has(id) && !ui.receipts?.has(id) && clean(d.text))
    .map(([id, d]) => `<article class="desk-card"><p class="desk-meta">${badge("rest", "Question closed")}</p>
      <p class="desk-asked">${esc(d.question, 600)}</p><p>It is no longer open. Your unsent words are kept here.</p><p class="desk-words desk-sent">${escapeHtml(d.text)}</p>
      <div class="desk-send"><button type="button" class="btn" data-copy="${escapeHtml(d.text)}">Copy my words</button>
      <button type="button" class="btn btn-ghost" data-drop="${escapeHtml(id)}">Throw away</button></div></article>`).join("");
  const answered = rows(snap.questions).filter((q) => q.status === "answered")
    .sort((a, b) => oldest("t")({ t: b.answer?.answered_utc }, { t: a.answer?.answered_utc })).slice(0, 10);
  const past = answered.length ? fold("answered", ui.open?.has("answered"), "Answered lately", `<ul class="desk-past">${answered.map((q) =>
    `<li>${open("past", "question", q.id, askLine(q, 160))}<span>${esc(answerText(q), 300)}</span></li>`).join("")}</ul>`) : "";
  return `<h2 id="desk-needs-title">Needs you${waiting.length ? ` <span class="desk-count">${waiting.length}</span>` : ""}</h2>
    ${sent}${left}${waiting.map((q) => questionCard(q, snap, ui)).join("") || `<p class="desk-empty">Nothing needs you right now.</p>`}${past}`;
}
const answerText = (q) => [rows(q.options).find((o) => o.id === q.answer?.option_id)?.label || q.answer?.option_id, q.answer?.text].map(clean).filter(Boolean).join(". ") || "No answer text";

function threadCard(t, snap, now) {
  const agents = threadAgents(t, snap.agents), working = agents.filter((a) => a.state === "working").length;
  return `<li class="desk-card desk-thread${isCold(t, now) ? " is-cold" : ""}"><p class="desk-meta">${threadBadge(t, now)}</p>
    <h3>${open("threads", "thread", t.id, esc(t.title, 160) || "Untitled thread", "desk-title")}</h3>
    ${clean(t.goal) ? `<p class="desk-goal">${esc(t.goal, 240)}</p>` : ""}
    <dl>${fact("Last result", t.last_result, 240)}${fact("Next step", t.next_step, 240)}${t.state === "moving" ? "" : fact("Reason", t.reason, 240)}</dl>
    <p class="desk-foot"><span>${age(t.updated_utc, now) ? `Changed ${ago(t.updated_utc, now)}` : "Last change unknown"}</span>
    <span>${agents.length ? `${plural(agents.length, "agent")}${working ? `, ${working} working` : ""}` : "No agent on it"}</span></p></li>`;
}

export function threadsHtml(snap, ui) {
  const { active, parked, done } = sortThreads(snap.threads, ui.now);
  const quiet = (items) => `<ul class="desk-past">${items.map((t) => `<li>${open("quiet", "thread", t.id, esc(t.title, 160) || "Untitled thread")}
    <span>${esc(t.state === "parked" ? clean(t.reason) || "No reason was given" : t.last_result, 300)}</span></li>`).join("")}</ul>`;
  return `<h2 id="desk-threads-title">Threads${active.length ? ` <span class="desk-count">${active.length}</span>` : ""}</h2>
    ${active.length ? `<ul class="desk-grid">${active.map((t) => threadCard(t, snap, ui.now)).join("")}</ul>` : `<p class="desk-empty">No active threads are recorded.</p>`}
    ${parked.length ? fold("parked", ui.open?.has("parked"), `Parked (${parked.length})`, quiet(parked)) : ""}
    ${done.length ? fold("done", ui.open?.has("done"), `Done (${done.length})`, quiet(done)) : ""}`;
}

function agentRow({ agent: a, depth, context }, now, place = "agents") {
  return `<li class="${context ? "is-context" : ""}" style="--depth:${Math.min(depth, 3)}">${open(place, "agent", a.id, `
    <span class="desk-who">${depth || a.parent_id ? `<small>Helper</small>` : ""}<strong>${esc(agentName(a), 120)}</strong></span>
    <span class="desk-doing">${esc(doingWords(a.doing), 160) || "Not known"}</span>
    <span class="desk-where">${harnessName(a)}${folderName(a.folder) ? `<small>${esc(folderName(a.folder), 60)}</small>` : ""}</span>
    <span class="desk-heard">${agentBadge(a)}<small>${ago(a.last_utc, now)}</small></span>`, "desk-row")}</li>`;
}

export function agentsHtml(snap, ui) {
  const filter = ui.filter || {};
  const { live, ended, total } = agentTree(snap.agents, filter);
  const select = (name, label, names, value) => `<label>${label}<select class="select" data-filter="${name}" data-k="filter:${name}"><option value="">All</option>${
    [...names].map(([id, word]) => `<option value="${id}"${id === value ? " selected" : ""}>${word}</option>`).join("")}</select></label>`;
  const isOpen = ui.open?.has("ended") || filter.state === "ended";
  const shown = ended.slice(0, ui.endedShown || ENDED_SHOWN), gone = ended.filter((r) => !r.context).length;
  const none = !total ? "No sessions were found." : filter.harness || filter.state ? "No session fits this filter." : "No session is running.";
  return `<div class="desk-bar"><h2 id="desk-agents-title">Agents${live.length ? ` <span class="desk-count">${live.filter((r) => !r.context).length}</span>` : ""}</h2>
    <div class="desk-filters">${select("harness", "Program", HARNESS, filter.harness)}${select("state", "State", AGENT_STATE, filter.state)}</div></div>
    ${live.length ? `<ul class="desk-agents">${live.map((r) => agentRow(r, ui.now)).join("")}</ul>` : filter.state === "ended" && gone ? "" : `<p class="desk-empty">${none}</p>`}
    ${gone ? fold("ended", isOpen, `Ended (${gone})`, isOpen ? `<ul class="desk-agents">${shown.map((r) => agentRow(r, ui.now, "ended")).join("")}</ul>
      ${ended.length > shown.length ? `<button type="button" class="btn" data-more="1" data-k="ended:more">Show more</button>` : ""}` : "") : ""}`;
}

/** Drafts of messages share the store with drafts of answers, under this prefix. */
export const SAY = "say:";
export const canTalk = (a) => Boolean(a && !a.parent_id && a.state !== "ended" && !clean(a.id).startsWith("log:"));

/** Sessions that wake up when the operator writes. */
export function listeningHtml(snap) {
  const ready = rows(snap.agents).filter((a) => a.listening && canTalk(a));
  return ready.length ? `<p class="desk-meta desk-listening"><span>Listening to you now:</span>${ready.map((a) =>
    `<button type="button" class="btn btn-sm" data-open="agent" data-id="${escapeHtml(a.id)}" data-k="${escapeHtml(`talk:${a.id}`)}">Talk to ${esc(agentName(a), 60)}</button>`).join("")}</p>` : "";
}

function talkHtml(a, ui) {
  if (!canTalk(a)) return a.parent_id ? `<p class="desk-quiet">A helper only hears the session that started it.</p>` : "";
  const key = SAY + a.id, id = escapeHtml(key), draft = ui.drafts?.get(key), busy = ui.busy?.has(key), error = ui.errors?.get(key);
  const how = a.listening ? "It is listening and wakes up when you send." : "It is not listening right now. Your message waits until it looks.";
  return `<label class="desk-label" for="desk-talk">Write to this session</label>
    <textarea id="desk-talk" class="textarea desk-text" rows="3" maxlength="4000" data-draft="${id}" data-k="panel:talk" placeholder="Enter sends, Shift+Enter starts a new line"${busy ? " readonly" : ""}>
${escapeHtml(draft?.text || "")}</textarea>
    ${error ? `<p class="desk-warn" role="alert">${esc(error)}</p>` : ""}
    <div class="desk-send"><button type="button" class="btn btn-primary" data-send="${id}" data-k="panel:tell"${busy || !clean(draft?.text) ? " disabled" : ""}>${busy ? "Sending…" : "Send"}</button>
    <span class="desk-quiet">${how} Direction only: pushes, deletes and spending still need your yes in its terminal.</span></div>`;
}

const part = (title, body) => `<section><h3>${title}</h3>${body}</section>`;
const explain = `<div class="desk-explain"><button type="button" class="btn" disabled aria-describedby="desk-explain-why">Explain this</button>
  <span id="desk-explain-why" class="desk-quiet">Not ready yet. A model on this computer will do this later.</span></div>`;
const codes = (pairs) => `<details class="desk-fold" data-fold="codes"><summary>Names and paths</summary><dl class="desk-codes">${pairs.map(([n, v]) => fact(n, v)).join("")}</dl></details>`;

/** The answer for one session. Any list of {role, text, utc} will do. */
function messagesHtml(detail, agent, now) {
  if (detail?.status === "error") return `<p class="desk-warn">The messages could not be read: ${esc(detail.error, 300)}</p>${clean(agent.last_text) ? `<p class="desk-words">${prose(agent.last_text)}</p>` : ""}`;
  if (detail?.status !== "ready") return `<p class="desk-quiet">Reading the last messages…</p>`;
  const said = list(detail.data?.said).filter((m) => m && typeof m === "object").map((m) => ({ role: "desk", text: m.text, utc: m.sent_utc, read: Boolean(m.read_utc) }));
  const messages = [...list(detail.data?.messages), ...said].filter((m) => m && typeof m === "object" && clean(m.text))
    .sort((a, b) => (timeOf(a.utc) || 0) - (timeOf(b.utc) || 0)).reverse();
  if (!messages.length) return `<p class="desk-quiet">No messages were found for this session.</p>`;
  return `<p class="desk-quiet">Newest first.${detail.data.cut ? " Older ones are not shown." : ""}</p><ol class="desk-messages">${messages.map((m) => {
    const desk = m.role === "desk", you = desk || ["user", "operator", "human"].includes(m.role);
    return `<li class="${you ? "is-you" : ""}"><span class="desk-label">${desk ? `You, from the Desk, ${m.read ? "read" : "not read yet"}` : you ? "To the agent" : "Agent"}${age(m.utc, now) ? `, ${ago(m.utc, now)}` : ""}</span><p class="desk-words">${prose(m.text, 6000)}</p></li>`;
  }).join("")}</ol>`;
}

export function panelHtml(route, snap, ui) {
  const now = ui.now, item = find({ thread: snap.threads, agent: snap.agents, question: snap.questions }[route.type], route.id);
  const head = (kind, title) => `<header class="desk-panel-head">${ui.depth > 1 ? `<button type="button" class="btn btn-sm" data-back="1" data-k="panel:back">Back</button>` : ""}
    <span class="desk-label">${kind}</span><button type="button" class="btn btn-sm" data-close="1" data-k="panel:close">Close</button></header>
    <h2 id="desk-panel-title" tabindex="-1">${title}</h2>`;
  const questions = (some) => some.map((q) => `<li>${open("panel", "question", q.id, askLine(q, 200))}</li>`).join("");
  if (!item) return `${head("Not found", "This is no longer in the list")}<p>It may have been removed, or its source could not be read just now.</p>`;
  if (route.type === "thread") {
    const agents = threadAgents(item, snap.agents), asked = openQuestions(snap.questions).filter((q) => q.thread_id === item.id);
    return `${head("Thread", esc(item.title, 300) || "Untitled thread")}<p class="desk-meta">${threadBadge(item, now)}<span>${age(item.updated_utc, now) ? `Changed ${ago(item.updated_utc, now)}` : "Last change unknown"}</span></p>
      <dl>${fact("Goal", item.goal)}${fact("Last result", item.last_result)}${fact("Next step", item.next_step)}${fact("Reason", item.reason)}</dl>${explain}
      ${asked.length ? part("Questions for you", `<ul class="desk-past">${questions(asked)}</ul>`) : ""}
      ${part("Agents on it", agents.length ? `<ul class="desk-voices">${agents.slice(0, 30).map((a) => `<li><div class="desk-meta">${open("panel", "agent", a.id, esc(agentName(a), 120))}${agentBadge(a)}<span>${harnessName(a)}, ${ago(a.last_utc, now)}</span></div>
        ${clean(a.last_text) ? `<p class="desk-words is-short">${prose(a.last_text, 500)}</p>` : `<p class="desk-quiet">No last message.</p>`}</li>`).join("")}</ul>${agents.length > 30 ? `<p class="desk-quiet">And ${agents.length - 30} more.</p>` : ""}` : `<p class="desk-quiet">No agent is linked to this thread.</p>`)}
      ${part("Evidence", evidenceDetail(item.evidence))}${codes([["Thread", item.id], ["Queue", item.queue_ids]])}`;
  }
  const thread = find(snap.threads, item.thread_id);
  if (route.type === "agent") {
    const parent = find(snap.agents, item.parent_id), helpers = rows(snap.agents).filter((a) => a.parent_id === item.id && a.id !== item.id).sort((a, b) => oldest("last_utc")(b, a));
    const asked = openQuestions(snap.questions).filter((q) => q.agent_id === item.id);
    return `${head(item.parent_id ? "Helper" : "Agent", esc(agentName(item), 300))}<p class="desk-meta">${agentBadge(item)}<span>${harnessName(item)}, last heard ${ago(item.last_utc, now)}</span></p>
      <dl>${fact("Doing", plain(item.doing))}${fact("Model", item.model)}</dl>
      ${talkHtml(item, ui)}
      ${thread || parent ? `<p class="desk-meta">${thread ? `<span>Thread:</span>${open("panel", "thread", thread.id, esc(thread.title, 160))}` : ""}${parent ? `<span>Started by:</span>${open("panel", "agent", parent.id, esc(agentName(parent), 120))}` : ""}</p>` : ""}${explain}
      ${asked.length ? part("Questions for you", `<ul class="desk-past">${questions(asked)}</ul>`) : ""}
      ${part("Last messages", messagesHtml(ui.detail?.id === item.id ? ui.detail : null, item, now))}
      ${helpers.length ? part(`Helpers (${helpers.length})`, `<ul class="desk-voices">${helpers.slice(0, 30).map((a) => `<li class="desk-meta">${open("panel", "agent", a.id, esc(agentName(a), 120))}${agentBadge(a)}</li>`).join("")}</ul>${helpers.length > 30 ? `<p class="desk-quiet">And ${helpers.length - 30} more.</p>` : ""}`) : ""}
      ${codes([["Folder", item.folder], ["Session", item.session_id], ["Agent", item.id]])}`;
  }
  const agent = find(snap.agents, item.agent_id), receipt = ui.receipts?.get(item.id);
  const body = receipt ? receiptCard(receipt, item.id, "panel") : item.status === "open" ? questionCard(item, snap, ui, "panel")
    : `<p class="desk-asked">${esc(item.text, 8000)}</p><p>${item.status === "answered" ? `Answered ${ago(item.answer?.answered_utc, now)}: <strong>${esc(answerText(item))}</strong>` : "The agent took this question back."}</p>`;
  const whole = item.source === "found" && item.status === "open" ? part("The whole message", `<p class="desk-words">${prose(item.text, 8000)}</p>`) : "";
  return `${head("Question", receipt ? "Your answer" : item.status === "open" ? "Waiting for you" : "Closed question")}${body}${explain}${whole}
    ${thread ? part("Thread", `<p>${open("panel-more", "thread", thread.id, esc(thread.title, 160))}</p><dl>${fact("Goal", thread.goal)}${fact("Last result", thread.last_result)}${fact("Next step", thread.next_step)}</dl>`) : ""}
    ${agent ? part("What the agent said last", `<p>${open("panel-more", "agent", agent.id, esc(agentName(agent), 120))}</p>${clean(agent.last_text) ? `<p class="desk-words">${prose(agent.last_text)}</p>` : `<p class="desk-quiet">No last message.</p>`}`) : ""}
    ${part("Evidence", evidenceDetail(item.evidence))}${codes([["Question", item.id], ["Agent folder", agent?.folder]])}`;
}

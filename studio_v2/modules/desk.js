/**
 * The Desk: what needs the operator, every thread of work, every agent, and a side panel to dig deeper.
 * It reads again when it is opened, when the tab is shown, after an answer, and when refresh() is called. No timer.
 */
import { requestJson } from "./api_client.js";
import { ENDED_SHOWN, SAY, agentsHtml, canAnswer, clean, listeningHtml, makeHash, needsHtml, omissionText, openQuestions, panelHtml, parseHash, summary, threadsHtml } from "./desk_view.js";
import { escapeHtml } from "./utils.js";

export const DRAFTS_KEY = "kvdeck_v2_desk_drafts";
const NARROW = "(max-width: 1180px)";

/** What to tell the operator when the snapshot cannot be read. */
export function explainFailure(err) {
  const code = clean(err?.payload?.code), said = clean(err?.payload?.error);
  if (/(^|_)(OFF|DISABLED)($|_)/i.test(code) || err?.payload?.enabled === false) {
    return { kind: "off", title: "The Desk is turned off", text: said || "Turn on the harness bridge in KVDeck Studio, then try again." };
  }
  if (err?.status === 404 && !code) return { kind: "off", title: "The Desk is not on this server yet", text: "This KVDeck server has no Desk. Restart it with a version that has one, then try again." };
  if (err?.status === 403) return { kind: "error", title: "KVDeck did not accept this page", text: said || "Reload the page and try again." };
  return { kind: "error", title: "The Desk could not be read", text: said || clean(err?.message) || "The server did not answer." };
}

export function loadDrafts(store) {
  try {
    const saved = JSON.parse(store.getItem(DRAFTS_KEY) || "[]");
    return new Map(saved.filter((x) => Array.isArray(x) && x[1] && typeof x[1] === "object"));
  } catch {
    return new Map();
  }
}

const SKELETON = `<div class="desk-main" data-desk="main"><div class="page-shell desk-shell">
  <header class="desk-head"><h1 class="desk-eyebrow" tabindex="-1" data-desk="title">Desk</h1>
    <p class="desk-summary" data-desk="summary">Looking at your agents…</p>
    <div class="desk-bar"><span class="desk-quiet" data-desk="checked"></span><button type="button" class="btn btn-sm" data-refresh="1" data-k="refresh">Refresh</button></div>
    <div data-desk="listening"></div>
    <div data-desk="notice"></div></header>
  <section data-desk="needs" aria-labelledby="desk-needs-title"></section>
  <section data-desk="threads" aria-labelledby="desk-threads-title"></section>
  <section data-desk="agents" aria-labelledby="desk-agents-title"></section></div></div>
  <div class="desk-shade" data-desk="shade" data-close="1" hidden></div>
  <aside class="desk-panel" data-desk="panel" aria-labelledby="desk-panel-title" hidden></aside>
  <p class="desk-say" role="status" data-desk="say"></p>`;

export function createDeskController({
  root = globalThis.document?.getElementById("desk-root"),
  request = requestJson,
  store = globalThis.sessionStorage,
  onOpen = () => {},
  onCount = () => {},
  now = () => Date.now(),
} = {}) {
  const ui = { now: now(), drafts: loadDrafts(store), receipts: new Map(), errors: new Map(), busy: new Set(), open: new Set(), filter: {}, endedShown: ENDED_SHOWN, detail: null, depth: 0 };
  const drawn = new Map(), el = {};
  let snap = null, problem = null, route = { type: "", id: "" }, visible = false, loading = null, again = false, opener = "", composing = false, waitingToDraw = false;

  /* ---------- drawing ---------- */

  const byKey = (key) => (key ? [...root.querySelectorAll("[data-k]")].find((x) => x.dataset.k === key) : null);
  /** Replace a part only when it changed. Typing is not a change, so a refresh leaves the text box alone. */
  function put(name, html) {
    const same = html.replace(/(<textarea[^>]*>)[^<]*/g, "$1").replace(/(data-send="[^"]*"[^>]*) disabled/g, "$1");
    if (drawn.get(name) === same) return;
    const active = globalThis.document?.activeElement, inside = active && el[name].contains?.(active);
    const mark = inside ? { key: active.dataset.k, start: active.selectionStart, end: active.selectionEnd, top: active.scrollTop } : null;
    drawn.set(name, same);
    el[name].innerHTML = html;
    const back = mark && byKey(mark.key);
    if (!back) return;
    back.focus({ preventScroll: true });
    if (typeof mark.start === "number") back.setSelectionRange(mark.start, mark.end);
    back.scrollTop = mark.top;
  }
  function draw() {
    if (!root) return;
    if (composing) { waitingToDraw = true; return; }
    ui.now = now();
    if (snap) {
      el.summary.textContent = summary(snap, ui.now);
      put("listening", listeningHtml(snap));
      put("needs", needsHtml(snap, ui));
      put("threads", threadsHtml(snap, ui));
      put("agents", agentsHtml(snap, ui));
    } else if (problem) el.summary.textContent = problem.title;
    drawNotice();
    drawPanel();
  }
  function drawNotice() {
    const missing = (Array.isArray(snap?.omissions) ? snap.omissions : []).map(omissionText).filter(Boolean);
    put("notice", (problem ? `<div class="desk-notice is-${problem.kind}" role="alert">${snap ? "<strong>This may be out of date</strong>" : ""}
      <span>${escapeHtml(snap ? `${problem.title}. ${problem.text}` : problem.text)}</span></div>` : "")
      + (missing.length ? `<details class="desk-missing" data-fold="missing"${ui.open.has("missing") ? " open" : ""}><summary data-k="fold:missing">What this page leaves out (${missing.length})</summary>
      <ul>${missing.map((m) => `<li>${escapeHtml(m)}</li>`).join("")}</ul></details>` : ""));
  }
  function drawPanel() {
    const on = Boolean(route.type && (snap || problem)), narrow = Boolean(globalThis.matchMedia?.(NARROW).matches);
    el.panel.hidden = !on;
    el.shade.hidden = !(on && narrow);
    el.main.inert = on && narrow;
    if (on) put("panel", panelHtml(route, snap || {}, ui));
    else { drawn.delete("panel"); el.panel.innerHTML = ""; }
  }
  const say = (text) => { el.say.textContent = text; };

  /* ---------- reading ---------- */

  async function readOnce() {
    try {
      const got = await request("/api/desk/snapshot");
      if (!got || got.ok === false || !Array.isArray(got.questions)) throw Object.assign(new Error("The answer had no Desk data."), { payload: got });
      snap = got;
      problem = null;
      el.checked.textContent = `Checked ${new Date(now()).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
      onCount(openQuestions(snap.questions).filter((q) => q.source !== "found").length);
    } catch (err) {
      problem = explainFailure(err);
    }
    draw();
  }
  /** Safe to call often: calls during a read become one more read. */
  function refresh() {
    if (loading) { again = true; return loading; }
    root?.setAttribute("aria-busy", "true");
    loading = (async () => {
      do { again = false; await Promise.all([readOnce(), readAgent()]); } while (again);
    })().finally(() => { loading = null; root?.setAttribute("aria-busy", "false"); });
    return loading;
  }
  async function readAgent() {
    if (route.type !== "agent") return;
    const id = route.id;
    if (ui.detail?.id !== id) ui.detail = { id, status: "loading" };
    try {
      const data = await request(`/api/desk/agent?id=${encodeURIComponent(id)}`);
      if (!data || data.ok === false) throw Object.assign(new Error("No messages came back."), { payload: data });
      if (ui.detail?.id === id) ui.detail = { id, status: "ready", data };
    } catch (err) {
      if (ui.detail?.id === id) ui.detail = { id, status: "error", error: clean(err?.payload?.error) || clean(err?.message) };
    }
    draw();
  }

  /* ---------- answering ---------- */

  function saveDraft(id, change) {
    const question = snap?.questions.find((q) => q?.id === id);
    const old = ui.drafts.get(id) || { option: "", text: "", question: clean(question?.text) };
    const next = { ...old, ...change };
    if (next.option || next.text) ui.drafts.set(id, next);
    else ui.drafts.delete(id);
    try { store.setItem(DRAFTS_KEY, JSON.stringify([...ui.drafts])); } catch { /* the draft still lives in this page */ }
  }
  /** Write to one session. */
  async function tell(key) {
    const draft = ui.drafts.get(key), text = draft?.text.trim(), agentId = key.slice(SAY.length);
    if (!text || ui.busy.has(key)) return;
    ui.busy.add(key);
    ui.errors.delete(key);
    draw();
    try {
      const got = await request("/api/desk/say", { method: "POST", body: { agent_id: agentId, text } });
      if (!got || got.ok !== true) throw Object.assign(new Error("The server did not confirm the message."), { status: 200, payload: got });
      saveDraft(key, { option: "", text: "" });
      drawn.delete("panel"); // the box must empty too
      say("Sent.");
    } catch (err) {
      const why = clean(err?.payload?.error) || clean(err?.message);
      ui.errors.set(key, err?.status ? `Not sent: ${why} Your words are still here.` : `The connection failed, so this may or may not have arrived. Refresh before you send it again. (${why})`);
    }
    ui.busy.delete(key);
    draw();
    byKey("panel:talk")?.focus();
    await refresh();
  }
  async function send(id) {
    if (id.startsWith(SAY)) return tell(id);
    const q = snap?.questions.find((x) => x?.id === id), draft = ui.drafts.get(id);
    if (!canAnswer(q) || !draft || ui.busy.has(id)) return;
    const option = (Array.isArray(q.options) ? q.options : []).find((o) => o && o.id === draft.option), text = draft.text.trim();
    if (!option && !text) return;
    ui.busy.add(id);
    ui.errors.delete(id);
    draw();
    try {
      const got = await request("/api/desk/answer", { method: "POST", body: { id, option_id: option ? option.id : null, text } });
      if (!got || got.ok !== true) throw Object.assign(new Error("The server did not confirm the answer."), { status: 200, payload: got });
      const kept = got.question?.answer?.text;  // the server hides secrets, so show the words it kept
      ui.receipts.set(id, { question: q.text, option: option && { label: option.label, effect: option.effect }, text: typeof kept === "string" ? kept : text, at: new Date(now()).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) });
      saveDraft(id, { option: "", text: "" });
      say("Answer sent. It is direction, not permission.");
    } catch (err) {
      const why = clean(err?.payload?.error) || clean(err?.message);
      ui.errors.set(id, err?.status ? `Not sent: ${why} Your words are still here.` : `The connection failed, so this may or may not have arrived. Refresh before you send it again. (${why})`);
    }
    ui.busy.delete(id);
    draw();
    const done = byKey(`panel:dismiss:${id}`) || byKey(`list:dismiss:${id}`);
    if (ui.receipts.has(id)) done?.focus();
    await refresh();
  }

  /* ---------- side panel and its link ---------- */

  function setRoute(next) {
    const moved = next.type !== route.type || next.id !== route.id;
    route = next;
    ui.depth = route.type ? Number(globalThis.history?.state?.desk) || 0 : 0;
    if (!moved) return draw();
    drawn.delete("panel");
    draw();
    if (route.type) {
      el.panel.scrollTop = 0;
      root.querySelector("#desk-panel-title")?.focus({ preventScroll: true });
      readAgent();
    } else {
      (byKey(opener) || el.title).focus({ preventScroll: true });
      opener = "";
    }
  }
  const address = (hash) => `${location.pathname}${location.search}${hash}`;
  function go(next) {
    if (!route.type) opener = document.activeElement?.dataset?.k || "";
    history.pushState({ desk: next.type ? ui.depth + 1 : 0 }, "", address(makeHash(next)));
    setRoute(next);
  }

  /* ---------- events ---------- */

  async function onClick(ev) {
    const t = ev.target.closest("button, [data-close]"), d = t?.dataset;
    if (!d) return;
    if (d.open) go({ type: d.open, id: d.id });
    else if (d.close) go({ type: "", id: "" });
    else if (d.back) history.back();
    else if (d.refresh) { await refresh(); say(problem ? problem.title : el.summary.textContent); }
    else if (d.pick) { saveDraft(d.id, { option: ui.drafts.get(d.id)?.option === d.pick ? "" : d.pick }); draw(); }
    else if (d.send) await send(d.send);
    else if (d.dismiss) { ui.receipts.delete(d.dismiss); draw(); if (!route.type) el.title.focus({ preventScroll: true }); }
    else if (d.drop) { saveDraft(d.drop, { option: "", text: "" }); draw(); }
    else if (d.more) { ui.endedShown += ENDED_SHOWN; draw(); }
    else if (d.copy !== undefined) {
      try { await navigator.clipboard.writeText(d.copy); say("Copied."); t.textContent = "Copied"; } catch { say("Copying did not work. Select the text and copy it yourself."); }
    }
  }
  function onInput(ev) {
    const id = ev.target.dataset?.draft;
    if (id === undefined) return;
    saveDraft(id, { text: ev.target.value });
    const draft = ui.drafts.get(id);
    for (const box of root.querySelectorAll("[data-draft]")) if (box !== ev.target && box.dataset.draft === id) box.value = ev.target.value;
    for (const b of root.querySelectorAll("[data-send]")) if (b.dataset.send === id) b.disabled = !(draft?.option || draft?.text.trim());
  }
  function onToggle(ev) {
    const key = ev.target.dataset?.fold;
    if (!key || key === "codes" || ui.open.has(key) === ev.target.open) return;
    if (ev.target.open) ui.open.add(key);
    else ui.open.delete(key);
    if (key === "ended") draw();
  }
  function onKey(ev) {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing && ev.target.dataset?.draft?.startsWith(SAY)) {
      ev.preventDefault();
      tell(ev.target.dataset.draft);
      return;
    }
    if (ev.key !== "Escape" || !visible || !route.type || ev.defaultPrevented || ev.isComposing) return;
    if (document.activeElement !== document.body && !root.contains(document.activeElement)) return;
    ev.preventDefault();
    go({ type: "", id: "" });
  }

  /** Call when the page is opened. */
  function show() {
    visible = true;
    const here = parseHash(location.hash);
    if (!here) history.replaceState({ desk: 0 }, "", address("#desk"));
    setRoute(here || { type: "", id: "" });
    return refresh();
  }
  /** Call when another page is opened. */
  function hide() {
    if (!visible) return;
    visible = false;
    if (parseHash(location.hash)) history.replaceState(null, "", address(""));
  }
  /** Call once at the start. Opens the Desk when the link points at it. */
  function wire() {
    if (!root) return;
    root.innerHTML = SKELETON;
    for (const x of root.querySelectorAll("[data-desk]")) el[x.dataset.desk] = x;
    root.addEventListener("click", onClick);
    root.addEventListener("input", onInput);
    root.addEventListener("change", (ev) => {
      const name = ev.target.dataset?.filter;
      if (name) { ui.filter[name] = ev.target.value; draw(); }
    });
    root.addEventListener("toggle", onToggle, true);
    root.addEventListener("compositionstart", () => { composing = true; });
    root.addEventListener("compositionend", () => { composing = false; if (waitingToDraw) { waitingToDraw = false; draw(); } });
    document.addEventListener("keydown", onKey);
    document.addEventListener("visibilitychange", () => { if (visible && document.visibilityState === "visible") refresh(); });
    globalThis.matchMedia?.(NARROW).addEventListener("change", () => { if (visible) drawPanel(); });
    window.addEventListener("popstate", () => {
      const here = parseHash(location.hash);
      if (here && !visible) onOpen();
      else if (visible) setRoute(here || { type: "", id: "" });
    });
    if (parseHash(location.hash)) onOpen();
  }
  return { wire, show, hide, refresh: () => (visible ? refresh() : Promise.resolve()), isVisible: () => visible };
}

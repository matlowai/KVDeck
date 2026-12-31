/**
 * Questions of an agent, and the lines that stand while a "Yes for this run" or a yes to read hidden files holds. Used by both pages of Studio.
 *
 * `answer(question, { approved, forRun, keep })` and `askAgain(runId, reading)` send what was clicked; if they fail the buttons can be pressed again.
 */
const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const TOUCH = "min-height:44px;min-width:56px;padding:0 10px;";

export function questionText(a) {
  if (a.asks) return { title: a.asks.title, body: a.asks.body }; // of an agent that uses this Studio, or a helper of one
  if (a.says) return a.says; // a connected tool: the words come with the question
  const args = a.arguments || {};
  const tool = a.tool_name || a.name || "tool";
  if (tool === "term.use_terminal") return { title: `${args.agent} wants to use your ${args.terminal}, with your logins. Yes holds for this conversation`, body: String(args.command || "") };
  if (tool === "term.run_command" && args.terminal) return { title: `The agent wants to type in ${args.terminal}`, body: String(args.command || "") };
  if (tool === "term.run_command") return { title: "The agent wants to run a command", body: String(args.command || "") };
  if (tool === "term.read_output") return { title: `The output holds text of ${(args["holds text of"] || []).join(", ")}. May the model read it?`, body: String(args.command || "") };
  if (tool === "write_file" && args.path) return { title: "The agent wants to write a file", body: args.text ? `${args.path}\n\n${args.text}` : String(args.path) };
  if (tool === "undo_last_answer") return { title: "The agent wants to take back its change of a file", body: `${args.path}\n\n${args.text}` };
  return { title: `Approval required: ${tool}`, body: JSON.stringify(args, null, 2) };
}

const named = (names) => (names.length > 3 ? `${names.slice(0, 3).join(", ")} and ${names.length - 3} more hidden files` : names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]);

export function approvalsHtml(pending, yes = []) {
  const button = (a, what, label, cls) =>
    `<button type="button" class="btn ${cls}" style="${TOUCH}" data-apr="${what}" data-apr-id="${esc(a.id || a.approval_id)}">${label}</button>`;
  const standing = yes.map((r) => `
    <div class="approval-card subcard" style="margin:8px 16px;display:flex;flex-direction:row;flex-wrap:wrap;gap:8px 12px;align-items:center;justify-content:space-between;">
      <span role="status" style="flex:1 1 160px;">${r.reads ? `The model may read ${esc(named(r.reads))} until this answer ends.` : `Commands of this run need no yes${r.commands ? ` (${r.commands} so far)` : ""}.`}</span>
      <button type="button" class="btn btn-secondary" style="${TOUCH}" data-apr-again="${esc(r.run_id)}"${r.reads ? " data-apr-reading" : ""}>Ask again</button>
    </div>`);
  const from = {};
  for (const a of pending) if (a.asks?.from) (from[a.asks.from] ||= []).push(a);
  return [...standing, ...pending.map((a) => {
    const { title, body } = questionText(a);
    const its = from[a.asks?.from] || [], lines = body.split("\n").length;
    return `
    <div class="approval-card subcard" role="group" aria-label="${esc(title)}" style="margin:8px 16px;">
      <strong style="overflow-wrap:anywhere;">${esc(title)}</strong>
      <pre tabindex="0" style="max-height:120px;overflow:auto;margin:6px 0;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;">${esc(body)}</pre>
      ${lines > 6 || body.length > 600 ? `<div style="font-size:12px;opacity:.8;">${lines > 1 ? `${lines} lines` : `${body.length} characters`}. Scroll in the box to see all.</div>` : ""}
      ${a.why ? `<div style="margin:6px 0;overflow-wrap:anywhere;">${esc(a.why)}${a.auto || a.run_id || a.reads || a.says ? "" : " So your yes for this run does not cover it."}</div>` : ""}
      ${a.asks?.note ? `<div style="margin:6px 0;overflow-wrap:anywhere;">${esc(a.asks.note)}</div>` : ""}
      <div style="display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end;">
        ${its.length > 1 && its[0] === a ? button(a, "none", `No to all ${its.length}`, "btn-danger-ghost btn-danger") : ""}
        ${button(a, "no", "No", "btn-danger-ghost btn-danger")}
        ${a.run_id || a.asks?.all ? button(a, "run", esc(a.asks?.all || "Yes for this run"), "btn-secondary") : ""}
        ${(a.choices || []).map((c) => button(a, `keep:${esc(c.id)}`, esc(c.label), "btn-secondary")).join("\n        ")}
        ${button(a, "yes", a.choices ? "Yes, this time" : "Yes", "btn-primary btn-emerald")}
      </div>
    </div>`;
  })].join("");
}

export function renderApprovals(host, { pending = [], yes = [], hidden = "is-hidden", answer, askAgain }) {
  const html = approvalsHtml(pending, yes);
  if (host.dataset.shown === html) return; // the keyboard stays where it is
  const here = host.contains(document.activeElement) ? document.activeElement.dataset : null;
  host.dataset.shown = html;
  host.innerHTML = html;
  host.classList.toggle(hidden, !html);
  const again = () => (host.dataset.shown = "");
  const on = (btn, act, by = () => true) => btn.addEventListener("click", async (ev) => {
    if (!by(ev)) return;
    btn.disabled = true;
    try {
      await act();
    } catch {
      btn.disabled = false;
      again();
    }
  });
  host.querySelectorAll("[data-apr]").forEach((btn) => {
    const a = pending.find((q) => String(q.id || q.approval_id) === btn.dataset.aprId), how = btn.dataset.apr;
    // What gives an agent from outside something is a press of the person, not of a script in the page.
    on(btn, () => answer(a, { approved: how === "yes" || how === "run" || how.startsWith("keep:"), forRun: how === "run" || how === "none", ...(how.startsWith("keep:") ? { keep: how.slice(5) } : {}) }), (ev) => how.startsWith("no") || !a?.asks || ev?.isTrusted !== false);
  });
  host.querySelectorAll("[data-apr-again]").forEach((btn) => on(btn, () => askAgain(btn.dataset.aprAgain, "aprReading" in btn.dataset)));
  if (here?.apr) [...host.querySelectorAll("[data-apr]")].find((b) => b.dataset.apr === here.apr && b.dataset.aprId === here.aprId)?.focus();
  else if (here?.aprAgain) host.querySelector("[data-apr-again]")?.focus();
}

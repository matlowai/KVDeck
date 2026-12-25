/**
 * Questions of an agent, and the line that stands while a "Yes for this run" holds. Used by both pages of Studio.
 *
 * `answer(question, { approved, forRun })` and `askAgain(runId)` send what was clicked; if they fail the buttons can be pressed again.
 */
const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const TOUCH = "min-height:44px;min-width:56px;padding:0 10px;";

export function questionText(a) {
  const args = a.arguments || {};
  const tool = a.tool_name || a.name || "tool";
  if (tool === "term.run_command") return { title: "The agent wants to run a command", body: String(args.command || "") };
  if (tool === "term.read_output") return { title: `The output holds text of ${(args["holds text of"] || []).join(", ")}. May the model read it?`, body: String(args.command || "") };
  if (tool === "write_file" && args.path) return { title: "The agent wants to write a file", body: args.text ? `${args.path}\n\n${args.text}` : String(args.path) };
  return { title: `Approval required: ${tool}`, body: JSON.stringify(args, null, 2) };
}

export function approvalsHtml(pending, yes = []) {
  const button = (a, what, label, cls) =>
    `<button type="button" class="btn ${cls}" style="${TOUCH}" data-apr="${what}" data-apr-id="${esc(a.id || a.approval_id)}">${label}</button>`;
  const standing = yes.map((r) => `
    <div class="approval-card subcard" style="margin:8px 16px;display:flex;flex-direction:row;flex-wrap:wrap;gap:8px 12px;align-items:center;justify-content:space-between;">
      <span role="status" style="flex:1 1 160px;">Commands of this run need no yes${r.commands ? ` (${r.commands} so far)` : ""}.</span>
      <button type="button" class="btn btn-secondary" style="${TOUCH}" data-apr-again="${esc(r.run_id)}">Ask again</button>
    </div>`);
  return [...standing, ...pending.map((a) => {
    const { title, body } = questionText(a);
    return `
    <div class="approval-card subcard" role="group" aria-label="${esc(title)}" style="margin:8px 16px;">
      <strong style="overflow-wrap:anywhere;">${esc(title)}</strong>
      <pre tabindex="0" style="max-height:120px;overflow:auto;margin:6px 0;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;">${esc(body)}</pre>
      ${a.why ? `<div style="margin:6px 0;overflow-wrap:anywhere;">${esc(a.why)} So your yes for this run does not cover it.</div>` : ""}
      <div style="display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end;">
        ${button(a, "no", "No", "btn-danger-ghost btn-danger")}
        ${a.run_id ? button(a, "run", "Yes for this run", "btn-secondary") : ""}
        ${button(a, "yes", "Yes", "btn-primary btn-emerald")}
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
  const on = (btn, act) => btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      await act();
    } catch {
      btn.disabled = false;
      again();
    }
  });
  host.querySelectorAll("[data-apr]").forEach((btn) =>
    on(btn, () => answer(pending.find((a) => String(a.id || a.approval_id) === btn.dataset.aprId), { approved: btn.dataset.apr !== "no", forRun: btn.dataset.apr === "run" })));
  host.querySelectorAll("[data-apr-again]").forEach((btn) => on(btn, () => askAgain(btn.dataset.aprAgain)));
  if (here?.apr) [...host.querySelectorAll("[data-apr]")].find((b) => b.dataset.apr === here.apr && b.dataset.aprId === here.aprId)?.focus();
  else if (here?.aprAgain) host.querySelector("[data-apr-again]")?.focus();
}

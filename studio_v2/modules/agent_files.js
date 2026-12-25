/**
 * The files that the coding agent writes, beside the conversation: a tab of the side pane with a list, and below it the text of one file as
 * it is on disk now. It follows the agent from file to file until the person picks one.
 */
import { escapeHtml } from "./utils.js";

export function filesHtml({ changed, shown, text, others }) {
  const row = (path, sign) => `<button type="button" class="review-file-row${path === shown ? " is-active" : ""}" data-agent-file="${escapeHtml(path)}">
      <span class="review-file-path mono">${escapeHtml(path)}</span>${sign ? `<span class="pill pill-emerald">${sign}</span>` : ""}</button>`;
  const list = [...changed.map((p) => row(p, "written")), ...others.map((p) => row(p, ""))].join("");
  const lines = text === null ? "" : String(text).split(/\r?\n/)
    .map((l, i) => `<div class="code-ln"><span class="code-ln-num">${i + 1}</span><span>${escapeHtml(l || " ")}</span></div>`).join("");
  return `
    <div class="split-pane-toolbar">
      <span class="mono muted-xs">${escapeHtml(shown || (changed.length ? "" : "What the coding agent writes appears here."))}</span>
      ${shown ? `<button type="button" class="btn btn-secondary btn-xs" data-agent-file-edit="${escapeHtml(shown)}">Open in the editor</button>` : ""}
    </div>
    <div class="review-file-list">${list || `<div class="muted-xs" style="padding:8px;">The folder has no files yet.</div>`}</div>
    ${shown ? `<div class="code-viewer mono">${lines}</div>` : ""}`;
}

/** `pane`: {show(tab), close(id), shown(id)} of the side pane. `list()`: the paths of the project. `read(path)`: its text. */
export function createAgentFiles({ pane, list, read, edit, onChange = () => {} }) {
  let changed = []; // the latest first
  let shown = "";
  let text = null;
  let others = [];
  let picked = false;
  let body = null;
  let turn = 0; // reading takes time, and only the last wish counts

  function draw() {
    if (!body?.isConnected || !pane.shown("agent_files")) return;
    const html = filesHtml({ changed, shown, text, others: others.filter((p) => !changed.includes(p)) });
    const at = body.querySelector(".review-file-list")?.scrollTop || 0;
    body.innerHTML = html;
    body.querySelector(".review-file-list").scrollTop = at;
  }
  function show(host) {
    if (body !== host) {
      body = host;
      host.addEventListener("click", (ev) => {
        const file = ev.target.closest("[data-agent-file]")?.dataset.agentFile;
        const wish = ev.target.closest("[data-agent-file-edit]")?.dataset.agentFileEdit;
        if (file) {
          picked = file !== changed[0]; // back at the latest one it follows again
          look(file);
        } else if (wish) edit(wish);
      });
    }
    draw();
  }
  async function look(path) {
    const mine = ++turn;
    let now;
    try {
      now = await read(path);
    } catch (err) {
      now = `${path} cannot be read: ${err.message}`;
    }
    if (mine !== turn) return;
    [shown, text] = [path, now];
    draw();
  }
  async function refresh() {
    others = await list().catch(() => others);
    draw();
  }

  return {
    count: () => changed.length,
    /** The agent has changed these files. */
    wrote(paths) {
      if (!paths.length) return;
      changed = [...paths, ...changed.filter((p) => !paths.includes(p))];
      onChange();
      if (!picked || paths.includes(shown)) look(picked ? shown : changed[0]);
      refresh();
    },
    open() {
      pane.show({ id: "agent_files", kind: "view", title: "Files", meta: { show } });
      refresh();
    },
    close: () => pane.close("agent_files"),
    clear() {
      [changed, shown, text, picked] = [[], "", null, false];
      turn++;
      draw();
      onChange();
    },
  };
}

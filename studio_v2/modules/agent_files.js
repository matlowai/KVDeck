/**
 * What the coding agent does to the files, beside the conversation: a tab of the side pane with the list, and below it one file with before
 * and after. It follows the agent from file to file until the person picks one.
 */
import { changesHtml, createDiffPane, drawList, wireChanges } from "./changes.js";
import { escapeHtml } from "./utils.js";

/** What the last run did, with the way to take all of it back: the line that stands at the top of the page while this list is closed. */
const runsHtml = (runs) => runs.map((r, i) => `<div class="change-run"><span>${escapeHtml(r.text)}</span><button type="button" class="btn btn-secondary btn-xs" data-run="${i}">${escapeHtml(r.button)}</button><button type="button" class="btn btn-ghost btn-xs" data-run-close="${i}">Close</button></div>`).join("");

/** `pane`: {show(tab), close(id), shown(id)} of the side pane. `edit(path, place)`: open it in the editor. */
export function createAgentFiles({ pane, changes, edit, onChange = () => {}, diffIn = createDiffPane }) {
  let latest = ""; // the file that the agent wrote last
  let shown = "";
  let from = "agent"; // or "git": since the last commit
  let picked = false;
  let body = null;
  let runs = [];
  let diff = null;

  const inSight = () => body?.isConnected && pane.shown("agent_files");
  function draw() {
    onChange();
    if (!inSight()) return;
    const list = body.querySelector(".change-list");
    const at = list.scrollTop;
    drawList(list, runsHtml(runs) + changesHtml(changes, `${from} ${shown}`, { git: true }));
    list.scrollTop = at;
  }
  function look(path, source = "agent") {
    [shown, from] = [path || "", source];
    draw();
    if (!inSight()) return;
    if (shown) diff.show(shown, from);
    else diff.clear();
  }
  /** The list is another one: the file in sight may be kept or taken back now, then the next one comes. */
  function next() {
    if (!picked) {
      const own = changes.files().some((f) => !f.command); // what the agent edited itself comes before what its commands wrote
      if (changes.row(latest) && !(own && changes.row(latest).command)) return look(latest);
      if (own && changes.row(shown)?.command !== false) return look(changes.first());
    }
    if (from === "git" && changes.git().some((f) => f.path === shown)) return look(shown, from);
    look(changes.row(shown) ? shown : changes.first());
  }
  changes.on(next);

  function show(host) {
    if (body !== host) {
      body = host;
      host.innerHTML = '<div class="change-list"></div><div class="change-file"></div>';
      diff = diffIn(host.querySelector(".change-file"), changes);
      host.addEventListener("click", (ev) => {
        const { run, runClose } = ev.target.closest("button")?.dataset || {};
        const of = runs[run ?? runClose];
        if (!of) return;
        if (runClose !== undefined) {
          runs = runs.filter((r) => r !== of);
          Promise.resolve(of.close?.()).finally(() => changes.load());
          return draw();
        }
        ev.target.disabled = true;
        Promise.resolve(of.run()).then(() => changes.load()).catch(() => { ev.target.disabled = false; });
      });
      wireChanges(host, changes, {
        choose(path, source) {
          picked = path !== latest || source === "git"; // back at the latest one it follows again
          look(path, source);
        },
        look: (path) => edit(path),
        edit: (path) => edit(path, { line: diff.line() }),
      });
    }
    next();
  }

  return {
    /** `now`: the lines of the last runs, {text, button, run(), close()}. */
    setRuns(now) {
      if (JSON.stringify(now) === JSON.stringify(runs)) return;
      runs = now;
      draw();
    },
    count: () => changes.count(),
    /** The agent has changed these files. */
    wrote(paths) {
      if (!paths.length) return;
      [latest] = paths;
      changes.load();
    },
    open() {
      pane.show({ id: "agent_files", kind: "view", title: "Changes", meta: { show } });
      changes.load();
    },
    close: () => pane.close("agent_files"),
    clear() {
      [latest, shown, picked, from] = ["", "", false, "agent"];
      draw();
    },
  };
}

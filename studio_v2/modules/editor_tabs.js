/**
 * The tabs above the editor: open files, and views such as the preview.
 *
 * A file that is only looked at has one tab, which the next file takes over. It gets its own as soon as something is typed in it or its
 * name is pressed twice. The open files are remembered for each project.
 */
import { escapeHtml } from "./utils.js";

const view = (id) => `/view/${id}`; // the path of a file in the project never starts with "/"

/**
 * @param host    where the tabs stand
 * @param show    ({path} | {view} | {}) => bring it into the editor's place; {}: nothing is open any more
 * @param moved   the tab in front is another one now, or there is none
 * @param leave   async (path) => may this file with unsaved text be closed? It has been saved or dropped then
 */
export function createEditorTabs({ host, show, leave, moved = () => {}, store = globalThis.localStorage }) {
  let tabs = []; // {key, path} or {key, view, label}, and `passing` for the one that the next file takes over
  let active = "";
  let used = []; // keys, the latest last
  let unsaved = [];
  let project = null;
  const wanted = new Set(); // pressed twice while the file was still on its way
  const find = (key) => tabs.find((t) => t.key === key);
  const nameOf = (t) => t.label || t.path.split("/").pop();

  function remember() {
    if (project === null) return;
    const files = tabs.filter((t) => t.path);
    try {
      store?.setItem(`kvdeck_v2_open_tabs:${project}`, JSON.stringify({ files: files.map((t) => [t.path, Boolean(t.passing)]), last: used.findLast((k) => find(k)?.path) || "" }));
    } catch { /* a page without storage forgets them with the reload */ }
  }

  function render() {
    const el = host();
    if (!el) return;
    const names = tabs.map(nameOf);
    el.innerHTML = tabs.map((t) => {
      const on = t.key === active;
      const name = nameOf(t);
      const twin = t.path && names.filter((n) => n === name).length > 1;
      const from = twin ? `<span class="code-tab-from">${escapeHtml(t.path.split("/").at(-2) || "/")}</span>` : "";
      const open = unsaved.includes(t.path);
      return `<div class="ws-tab code-tab${on ? " is-active" : ""}${t.passing ? " is-passing" : ""}${open ? " is-unsaved" : ""}" role="tab" tabindex="${on ? 0 : -1}" aria-selected="${on}" data-tab="${escapeHtml(t.key)}" title="${escapeHtml(t.path || name)}${open ? " (not saved)" : ""}">
        <span class="code-tab-name">${escapeHtml(name)}</span>${from}<button type="button" class="code-tab-close" tabindex="-1" aria-label="Close ${escapeHtml(name)}${open ? ", not saved" : ""}" title="Close (Alt+W)">${open ? '<span class="ws-file-dot is-unsaved"></span>' : ""}<span class="code-tab-x">×</span></button></div>`;
    }).join("");
    el.querySelector?.(".is-active")?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }

  function activate(key) {
    active = key;
    used = [...used.filter((k) => k !== key && find(k)), key];
    remember();
    render();
    moved(find(key));
  }
  function add(tab) {
    if (tab.view && find(tab.key)) Object.assign(find(tab.key), tab);
    if (!find(tab.key)) {
      const at = tab.passing ? tabs.findIndex((t) => t.passing) : -1;
      if (at >= 0) tabs[at] = tab;
      else tabs.splice(tabs.findIndex((t) => t.key === active) + 1 || tabs.length, 0, tab);
    }
    activate(tab.key);
  }
  const go = (t) => t && show(t.path ? { path: t.path } : { view: t.view });

  async function close(key) {
    const tab = find(key);
    if (!tab) return true;
    if (tab.path && unsaved.includes(tab.path) && !(await leave(tab.path))) return false;
    const at = tabs.indexOf(find(key));
    if (at < 0) return true;
    tabs.splice(at, 1);
    used = used.filter((k) => k !== key);
    if (key === active) {
      active = "";
      moved(null);
      const next = find(used.at(-1)) || tabs[Math.min(at, tabs.length - 1)];
      if (next) go(next);
      else show({});
    }
    remember();
    render();
    return true;
  }
  async function closeAll(keep = () => false) {
    for (const t of tabs.filter((x) => !keep(x))) if (!(await close(t.key))) return;
  }

  const of = (ev) => ev.target.closest("[data-tab]")?.dataset.tab;
  function wire() {
    const el = host();
    el?.addEventListener("click", (ev) => {
      const key = of(ev);
      if (!key) return;
      if (ev.target.closest(".code-tab-close")) close(key);
      else go(find(key));
    });
    el?.addEventListener("mousedown", (ev) => {
      if (ev.detail === 2) keep(of(ev));
      if (ev.button === 1 && of(ev)) ev.preventDefault(); // else the middle button starts to scroll
    });
    el?.addEventListener("auxclick", (ev) => ev.button === 1 && of(ev) && close(of(ev)));
    el?.addEventListener("keydown", (ev) => {
      const at = tabs.findIndex((t) => t.key === of(ev));
      if (at < 0) return;
      const to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: tabs.length - 1 }[ev.key];
      if (to !== undefined) el.children[(to + tabs.length) % tabs.length].focus();
      else if (ev.key === "Enter" || ev.key === " ") go(tabs[at]);
      else if (ev.key === "Delete") close(tabs[at].key);
      else return;
      ev.preventDefault();
    });
  }
  function keep(key) {
    const t = find(key);
    if (!t && key) wanted.add(key);
    if (!t?.passing) return;
    delete t.passing;
    remember();
    render();
  }

  return {
    render, close, closeAll, keep, wire,
    active: () => find(active) || null,
    /** The open files, the one that was used last first. */
    lately: () => [...tabs].filter((t) => t.path).sort((a, b) => used.indexOf(b.key) - used.indexOf(a.key)).map((t) => t.path),
    /** The editor shows this file now. `was`: the name that it had until now. */
    file(path, was) {
      const old = was && find(was);
      if (old) {
        tabs = tabs.filter((t) => t.key !== path);
        Object.assign(old, { key: path, path });
        used = used.map((k) => (k === was ? path : k));
      }
      add({ key: path, path, passing: !wanted.delete(path) && !unsaved.includes(path) });
    },
    /** Files have other names now: `to(path)` says which. The tabs stay where they are, and so does the one in front. */
    renamed(to) {
      const key = (k) => (find(k)?.path ? to(k) : k);
      [active, used] = [key(active), used.map(key)];
      tabs = tabs.filter((t) => !(t.path && to(t.path) === t.path && tabs.some((o) => o !== t && o.path && to(o.path) === t.path && to(o.path) !== o.path))); // of a file that had the name before
      for (const t of tabs) if (t.path) t.key = t.path = to(t.path);
      remember();
      render();
    },
    /** The open files. */
    paths: () => tabs.filter((t) => t.path).map((t) => t.path),
    view: (id, label) => add({ key: view(id), view: id, label }),
    unsaved(paths) {
      unsaved = paths;
      for (const t of tabs) if (paths.includes(t.path)) delete t.passing;
      remember();
      render();
    },
    /** One further to the right or left, or the tab with this number. */
    step: (by) => go(tabs[(tabs.findIndex((t) => t.key === active) + by + tabs.length) % tabs.length]),
    nth: (n) => go(tabs[n]),
    /** The files that were open in this project. Returns the one that was in the editor. */
    recall(root) {
      if (root === project) return find(active)?.path || used.findLast((k) => find(k)?.path) || "";
      project = root;
      let kept = {};
      try { kept = JSON.parse(store?.getItem(`kvdeck_v2_open_tabs:${root}`) || "{}"); } catch { /* as if nothing was open */ }
      tabs = (kept.files || []).map(([path, passing]) => ({ key: path, path, ...(passing ? { passing } : {}) }));
      [active, used] = ["", kept.last ? [kept.last] : []];
      render();
      return kept.last || "";
    },
  };
}

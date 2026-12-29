/**
 * What the person does to files in the tree: new, another name or place, delete, and back again (kvlink/studio/by_hand.py does it).
 * Whatever is asked or said here names the file, and behind each thing that was done stands "Undo".
 */
import { requestJson } from "./api_client.js";
import { ask, askName } from "./ask.js";
import { showToast } from "./utils.js";

const call = (what, body) => requestJson(`/api/studio/files/by_hand/${what}`, { method: "POST", body });
const nameOf = (path) => path.split("/").pop();
const folderOf = (path) => path.split("/").slice(0, -1).join("/");
const under = (folder, name) => (folder ? `${folder}/${name}` : name);
/** Which path a file has now that this file or folder has another name. */
export const nameNow = (from, to) => (path) => (path === from || String(path).startsWith(`${from}/`) ? to + path.slice(from.length) : path);

/** Two texts that are not saved would get one name: one is of a file that is gone, and now another file has its name. Then this one gets a free name. */
export function nameForBoth(now, unsaved, taken) {
  const free = new Map();
  for (const path of unsaved) {
    if (now(path) !== path || !unsaved.some((other) => other !== path && now(other) === path)) continue;
    const at = marked(path)[1];
    let n = 2;
    const name = () => `${path.slice(0, at)} (${n})${path.slice(at)}`;
    while (taken.includes(name()) || unsaved.includes(name())) n += 1;
    free.set(path, name());
  }
  return { now: (path) => free.get(path) ?? now(path), free };
}

/** The name in a path without its ending: that is what one wants to change. */
export function marked(path, folder) {
  const start = path.length - nameOf(path).length;
  const dot = path.lastIndexOf(".");
  return [start, folder || dot <= start ? path.length : dot];
}

/**
 * @param changed  async () => read the tree anew
 * @param settled  async () => no save is on its way any more
 * @param renamed  ([{from, to}]) => tabs and unsaved texts go along
 * @param gone     (path, back) => a file or folder is not there any more, or there again
 * @param reveal   (path, {open}) => show it in the tree, or open it
 * @param unsaved  () => the paths with text that is not saved
 */
export function createFilesByHand({ changed, settled, renamed, gone, reveal, unsaved }) {
  const done = []; // the steps that were done here, the last one at the end

  async function takeBack(step) {
    done.splice(done.indexOf(step), 1);
    try {
      await settled();
      const res = await requestJson("/api/studio/undo", { method: "POST", body: { event_id: step.undo } });
      if (res.ok) step.back?.();
      showToast(res.ok ? `Taken back: ${res.label}` : res.error, !res.ok);
    } catch (err) {
      showToast(err.message, true);
    }
    await changed();
  }
  /** It was done: say so, with the way back beside it. */
  async function tell(res, back) {
    if (!res.undo) {
      if (res.text) showToast(res.text);
    } else {
      const step = { undo: res.undo, back };
      done.push(step);
      showToast(res.text, false, { button: "Undo", run: () => done.includes(step) && takeBack(step) });
    }
    await changed();
  }
  const failed = (err) => showToast(err.message, true);

  async function make(folder, isFolder) {
    const what = isFolder ? "New folder" : "New file";
    const start = folder ? `${folder}/` : "";
    let made = null;
    await askName({
      text: `${what}${folder ? ` in ${folder}` : ""}`, value: start, from: start.length, to: start.length, button: "Make it",
      run: async (path) => { made = await call("make", { path, folder: isFolder }); },
    });
    if (!made) return;
    await tell(made);
    reveal(made.path, { open: !isFolder });
  }

  async function giveName(row, to) {
    if (unsaved().some((path) => nameNow(to, "")(path) !== path)) throw new Error(`An open tab still has text for ${to} that is not saved. Save it or close the tab first.`);
    await settled(); // a save that is on its way has the old name
    const res = await call("rename", { path: row.path, to });
    if (res.undo) renamed([{ from: row.path, to: res.path }]);
    return res;
  }
  async function rename(row) {
    let res = null;
    const [from, to] = marked(row.path, row.kind === "folder");
    await askName({
      text: `Rename or move ${nameOf(row.path)}`, value: row.path, from, to, button: "Rename", run: async (path) => { res = await giveName(row, path); },
    });
    if (!res) return;
    await tell(res);
    reveal(res.path, {});
  }
  /** It was dragged onto a folder. "" is the project itself. */
  async function move(row, folder) {
    if (folder === folderOf(row.path) || nameNow(row.path, "")(folder) !== folder) return;
    if (!(await ask(`Move ${row.path} into ${folder || "the project's own folder"}?`, [["Move", true], ["Cancel", null]]))) return;
    try {
      const res = await giveName(row, under(folder, nameOf(row.path)));
      await tell(res);
      reveal(res.path, {});
    } catch (err) {
      failed(err);
    }
  }

  async function remove(row) {
    try {
      await settled();
      const { text, for_good } = await call("delete", { path: row.path, look: true });
      const inIt = (path) => nameNow(row.path, "")(path) !== path;
      const typed = unsaved().filter(inIt);
      const stays = typed.length ? ` The text in ${typed.length === 1 ? nameOf(typed[0]) : `${typed.length} files`} that is not saved stays open in its tab.` : "";
      if (!(await ask(text + stays, [[for_good ? "Delete for good" : "Delete", true], ["Cancel", null]]))) return;
      const res = await call("delete", { path: row.path, for_good });
      if (!res.stays) gone(res.path);
      await tell(res, () => gone(res.path, true)); // a tab that stayed hears that its file is there again
    } catch (err) {
      failed(err);
    }
  }

  // ---- the menu ----
  let menu = null;
  function closeMenu(back = false) {
    const list = menu?.list;
    menu?.el.remove();
    menu = null;
    if (back) list?.focus();
  }
  /** `row`: null for the project itself. At {x, y} on the page. */
  function openMenu(row, { x, y }, list) {
    closeMenu();
    const folder = !row ? "" : row.kind === "folder" ? row.path : folderOf(row.path);
    const items = [["New file…", "", () => make(folder, false)], ["New folder…", "", () => make(folder, true)]];
    if (row) items.push(["Rename or move…", "F2", () => rename(row)], ["Delete…", "Del", () => remove(row)]);
    const el = document.createElement("div");
    el.className = "workspace-lab-menu ws-file-menu";
    el.setAttribute("role", "menu");
    el.setAttribute("aria-label", row ? row.path : "Files of this project");
    el.append(...items.map(([label, key, run]) => {
      const b = Object.assign(document.createElement("button"), { type: "button", className: "flyout-item", textContent: label });
      b.setAttribute("role", "menuitem");
      if (key) b.append(Object.assign(document.createElement("span"), { className: "flyout-item-sub", textContent: key }));
      b.addEventListener("click", () => { closeMenu(true); run(); });
      return b;
    }));
    el.addEventListener("keydown", (ev) => {
      const all = [...el.children];
      const step = { ArrowDown: 1, ArrowUp: -1 }[ev.key];
      if (step) all[(all.indexOf(document.activeElement) + step + all.length) % all.length].focus();
      else if (ev.key === "Escape" || ev.key === "Tab") closeMenu(true);
      else return;
      ev.preventDefault();
      ev.stopPropagation();
    });
    document.body.append(el);
    menu = { el, list };
    const { width, height } = el.getBoundingClientRect();
    el.style.left = `${Math.max(4, Math.min(x, window.innerWidth - width - 4))}px`;
    el.style.top = `${Math.max(4, Math.min(y, window.innerHeight - height - 4))}px`;
    el.firstChild.focus();
  }

  return {
    make, rename, move, remove, openMenu, closeMenu, tell,
    /** Ctrl+Z in the tree. */
    back() {
      const step = done.at(-1);
      if (step) return takeBack(step);
      showToast("Nothing was done here that could be taken back.");
      return undefined;
    },
    menuOpen: (target) => Boolean(menu?.el.contains(target)),
  };
}

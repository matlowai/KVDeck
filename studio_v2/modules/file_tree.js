/**
 * The files of the project as a tree: what it holds and which rows are to be seen. No page is needed here (see workspace_files.js).
 *
 * Only the rows in sight are drawn, so a project with many thousand files opens as quickly as a small one.
 */

const byName = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" }).compare;

function folder(name, path) {
  return { name, path, folders: new Map(), files: [], count: 0, unread: false };
}

/**
 * @param files  [{path, mode, hidden}]: the text files
 * @param rest   names of everything else; with "/" at the end: a folder that is not looked into
 * @param inside Map folder -> its names, of such folders that the person opened
 * @param empty  folders with nothing in them
 */
export function buildTree(files = [], rest = [], inside = new Map(), empty = []) {
  const root = folder("", "");
  const into = (parts, count) => {
    let at = root;
    root.count += count;
    parts.forEach((name, i) => {
      if (!at.folders.has(name)) at.folders.set(name, folder(name, parts.slice(0, i + 1).join("/")));
      at = at.folders.get(name);
      at.count += count;
    });
    return at;
  };
  const known = new Set();
  for (const file of files) {
    const path = String(file?.path ?? file ?? "");
    if (!path || known.has(path)) continue;
    known.add(path);
    const parts = path.split("/");
    const name = parts.pop();
    into(parts, 1).files.push({ ...(typeof file === "object" ? file : {}), path, name });
  }
  (function add(names) {
    for (const path of names) {
      if (known.has(path)) continue;
      const parts = path.replace(/\/$/, "").split("/");
      if (path.endsWith("/")) {
        const at = into(parts, 0);
        at.unread = true;
        add(inside.get(at.path) || []);
      } else {
        const name = parts.pop();
        into(parts, 0).files.push({ path, name, quiet: true });
      }
    }
  })(rest);
  for (const path of empty) into(path.split("/"), 0);
  return root;
}

/** Everything that is typed has to be in the name, in any order. */
export function fits(path, words) {
  const low = path.toLowerCase();
  return words.every((w) => low.includes(w));
}

/**
 * The rows from top to bottom. Folders that hold nothing but one folder share a row ("src/components").
 * `open`: paths of open folders. With words to look for, everything that fits is shown, whatever is open.
 */
export function rowsOf(root, open, filter = "") {
  const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
  const rows = [];
  function walk(at, depth) {
    for (let one of [...at.folders.values()].sort((a, b) => byName(a.name, b.name))) {
      let name = one.name;
      while (one.folders.size === 1 && !one.files.length && !one.unread) {
        [one] = one.folders.values();
        name += `/${one.name}`;
      }
      const row = { kind: "folder", path: one.path, name, depth, count: one.count, unread: one.unread, open: words.length > 0 || open.has(one.path) };
      const before = rows.push(row);
      if (one.unread) row.open = open.has(one.path); // a search does not go into it by itself
      if (one.unread && words.length && fits(one.path, words)) continue;
      if (row.open) walk(one, depth + 1);
      if (words.length && rows.length === before) rows.pop();
    }
    for (const file of [...at.files].sort((a, b) => byName(a.name, b.name))) {
      if (words.length && !fits(file.path, words)) continue;
      rows.push({ kind: "file", depth, ...file });
      if (file.hidden && file.hidden !== "Hidden from models.") rows.push({ kind: "why", depth: depth + 1, path: file.path, text: file.hidden });
    }
  }
  walk(root, 0);
  return rows;
}

/** The folders above a file. */
export function above(path) {
  const parts = path.split("/").slice(0, -1);
  return parts.map((_, i) => parts.slice(0, i + 1).join("/"));
}

/** Folder → how many files below it are in this set. */
export function countAbove(paths) {
  const counts = new Map();
  for (const p of paths) for (const f of above(p)) counts.set(f, (counts.get(f) || 0) + 1);
  return counts;
}

/** Which folders are open at first: level by level, as long as all rows fit on the screen. */
export function openAtFirst(root, room) {
  let open = new Set();
  for (;;) {
    const closed = rowsOf(root, open).filter((r) => r.kind === "folder" && !r.open && !r.unread);
    if (!closed.length) return open;
    const next = new Set([...open, ...closed.map((r) => r.path)]);
    if (rowsOf(root, next).length > room) return open;
    open = next;
  }
}

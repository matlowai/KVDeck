/** Ctrl+P: a file by some letters of its name. No page is needed here (command_palette.js shows it). */

/** Best way to find these letters in this order from `from` on, or -1. Letters that follow each other or begin a word count more. */
function along(path, low, letters, from) {
  let at = from - 1;
  for (const c of letters) if ((at = low.indexOf(c, at + 1)) < 0) return -1; // most paths end here
  const begins = (i) => i === from || /[^a-zA-Z0-9]/.test(path[i - 1]) || (/[A-Z]/.test(path[i]) && !/[A-Z]/.test(path[i - 1]));
  let before = []; // the best score with the last letter at this place
  for (const [k, c] of [...letters].entries()) {
    const now = [];
    let best = k ? -1 : 0;
    for (let i = from; i < low.length; i++) {
      if (k) best = Math.max(best, before[i - 1] ?? -1);
      if (low[i] === c && best >= 0) now[i] = Math.max((before[i - 1] ?? -99) + 8, best + (begins(i) ? 6 : 1));
    }
    before = now;
  }
  return Math.max(...before.filter((x) => x !== undefined));
}

/** How well these letters fit a path, or -1. The name of the file counts more than its folders ("cscm" finds CloudSaveConflictModal.vue). */
export function fit(path, letters) {
  const low = path.toLowerCase();
  const name = path.lastIndexOf("/") + 1;
  const inName = low.indexOf(letters, name);
  if (inName >= 0) return 1000 - (inName === name ? 0 : 100) - (path.length - name - letters.length) - path.length / 1000;
  const best = along(path, low, letters, name);
  if (best >= 0) return 300 + best - path.length / 1000;
  if (low.includes(letters)) return 200 - path.length / 1000;
  const whole = along(path, low, letters, 0);
  return whole < 0 ? -1 : Math.max(0, Math.min(whole, 190) - path.length / 1000);
}

/** "main.js:42" → the words to look for, and the line. */
export function splitQuery(text) {
  const [, words, line, column] = /^(.*?)(?::(\d+)(?::(\d+))?)?:?$/.exec(text.trim());
  return { words: words.toLowerCase().split(/\s+/).filter(Boolean), line: Number(line) || 0, column: Number(column) || 1 };
}

/** The best first. Without letters: the files that were open lately, then all. */
export function findFiles(paths, words, lately = []) {
  if (!words.length) return [...lately.filter((p) => paths.includes(p)), ...paths.filter((p) => !lately.includes(p))];
  const recent = new Set(lately);
  return paths
    .map((path) => [path, words.reduce((sum, w) => { const f = fit(path, w); return f < 0 || sum < 0 ? -1 : sum + f; }, recent.has(path) ? 20 : 0)])
    .filter(([, score]) => score >= 0)
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
    .map(([path]) => path);
}

/**
 * When a question gets no answer: what happened and what to do, in plain words. The technical text goes along in small print, for who asks about it.
 *
 * `server`: the address of the model server that the page believes in. `loadable`: the names of the models that KVDeck can load itself.
 */
const NO_SERVER = /^Backend \([^)]*\) offline\b|Connection refused|No route to host|Name or service not known/i;
const NO_KVDECK = /^(?:NetworkError|Failed to fetch|Load failed|network error|Error in input stream)/i;

export function troubleOf(error, { server = "", loadable = [] } = {}) {
  const raw = String(error || "").trim();
  if (NO_SERVER.test(raw)) {
    if (loadable.length) return { text: `No model server answers${server ? ` at ${server}` : ""}. KVDeck can load ${loadable.join(" or ")}: choose it under the model's name in the box below, then send again.`, raw };
    return { text: `No model server answers${server ? ` at ${server}` : ""}. Start one, or choose another under the model's name in the box below, then send again.`, raw };
  }
  if (NO_KVDECK.test(raw)) return { text: "KVDeck does not answer. Does it still run in its terminal? Start it again there, then send again.", raw };
  return { text: raw ? `That did not work: ${raw}` : "That did not work, and KVDeck does not say why.", raw: "" };
}

/**
 * The page was opened and KVDeck did not answer, as after a restart that takes a while: say so once, and start again by itself.
 * By the clock, because nothing can tell a page that a program has started. Not if KVDeck has refused the page: that stays so.
 */
export function startLater(err, start, { say, first = true, later = setTimeout, wait = 3000 } = {}) {
  if (err?.status === 401 || err?.status === 403) {
    say(`KVDeck did not let this page in: ${err.message}`);
    return false;
  }
  if (first) say(err?.status ? `KVDeck has a problem: ${err.message}. This page tries again by itself.` : "KVDeck does not answer. Does it still run in its terminal? This page tries again by itself.");
  later(start, wait);
  return true;
}

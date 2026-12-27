/**
 * Coming back to an answer (kvlink/studio/going_on.py): KVDeck goes on answering while the page is away. A page that is opened, wakes up or
 * did not ask itself finds the running answer in the state and reads it from its beginning. If it has ended meanwhile, the page stands at it.
 */
export const ASKING_KEY = "kvdeck_v2_asking";
const READY = "● Answer ready";

/**
 * `join(answer)`: show and read this running answer. `land()`: bring the last question and its answer into sight. `putBack(text)`: into the box.
 * What this tab is asking stands in its own storage, so that a question is not lost between the click and KVDeck.
 */
export function createComeBack({ state, join, land, putBack, doc = globalThis.document, store = globalThis.sessionStorage }) {
  const mine = new Set(); // answers that this page has read to the end, or is reading
  let title = "";
  let toLand = false;

  const read = () => {
    try {
      return JSON.parse(store?.getItem(ASKING_KEY) || "null");
    } catch {
      return null;
    }
  };
  function write(what) {
    try {
      if (what) store?.setItem(ASKING_KEY, JSON.stringify(what));
      else store?.removeItem(ASKING_KEY);
    } catch {
      // a page without storage cannot remember it
    }
  }
  const here = () => state.studioState?.activeThreadId || "";
  function front() {
    if (title) doc.title = title;
    title = "";
    if (toLand && !state.chatStreaming) land();
    toLand = false;
  }
  doc?.addEventListener?.("visibilitychange", () => doc.hidden || front());

  return {
    /** A question leaves the box. Not in incognito: nothing of that is kept, not here either. */
    asks: (question) => write(state.ephemeralMode ? null : { question, thread: here(), id: "" }),
    /** KVDeck has it and keeps it from now on. */
    named(id, question) {
      if (!id) return;
      mine.add(id);
      write(state.ephemeralMode ? null : { question, thread: here(), id });
    },
    /** The line was cut, but KVDeck may still be answering: this answer may be read once more. */
    cut: (id) => mine.delete(id),
    /** The answer is over and this page has all of it. `there`: it has words, so there is something to come back to. */
    ended(there = true) {
      write(null);
      if (!doc?.hidden || !there) return;
      title ||= doc.title;
      doc.title = `${READY} · ${title}`;
      toLand = true;
    },
    /** After each look at the state. `changed`: the conversation on the page is another one than before. */
    look({ changed = false } = {}) {
      if (state.chatStreaming || state.privateDraft || state.ephemeralMode) return; // an incognito page shows nothing of the others
      const running = (state.studioState?.running || []).find((a) => a.thread_id === here() && !mine.has(a.id));
      if (running) {
        mine.add(running.id);
        join(running);
        return;
      }
      const asked = read();
      if (!asked || asked.thread !== here()) return;
      if (asked.id && !changed) return; // KVDeck has not written it down yet; it says so when it has
      write(null);
      if (!asked.id) putBack(asked.question); // it never arrived
      else if (doc?.hidden) this.ended();
      else land();
    },
  };
}

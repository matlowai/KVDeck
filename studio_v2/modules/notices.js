/**
 * What Studio has to tell the person: damaged rules, a tag without effect, a Forget that is not finished.
 *
 * A toast is gone after three seconds. These stay until they are closed, or until the reason is gone.
 */

const MOST = 5;

export const RECORDED_TURNS_STAY =
  "Forget takes a file out of the deck and off the model server, unless another KVDeck has it loaded too; then it says so. Recorded chats keep the text of files that were loaded when a question was asked; forgetting those is not possible yet.";

export function createNotices(doc = globalThis.document) {
  let shown = []; // { text, standing, about }
  const closed = new Set();

  /** The page begins below them, if any is in sight, so that they never lie over a button (`--notices` in layout.css). */
  function room() {
    const high = doc.getElementById("studio-notices")?.offsetHeight || 0;
    if (high) doc.documentElement?.style?.setProperty?.("--notices", `${high + 16}px`); // 8 above and 8 below
    else doc.documentElement?.style?.removeProperty?.("--notices");
  }

  function render() {
    let box = doc.getElementById("studio-notices");
    if (!shown.length) {
      const wasHere = box?.contains(doc.activeElement);
      box?.remove();
      doc.documentElement?.style?.removeProperty?.("--notices");
      if (wasHere) doc.getElementById("chat-input")?.focus();
      return;
    }
    if (!box) {
      box = doc.createElement("div");
      box.id = "studio-notices";
      box.setAttribute("role", "status");
      box.style.cssText =
        "position:fixed;left:50%;top:8px;transform:translateX(-50%);z-index:90000;display:grid;grid-template-columns:minmax(0,1fr);gap:8px;" +
        "width:min(680px,calc(100vw - 32px));max-height:50vh;overflow:auto;";
      doc.body.prepend(box); // the first stop of the Tab key
      if (globalThis.ResizeObserver) new ResizeObserver(room).observe(box);
    }
    const at = [...box.children].findIndex((row) => row.contains(doc.activeElement));
    const words = at < 0 ? "" : box.children[at].firstChild.textContent;
    box.replaceChildren(...shown.map((notice) => {
      const row = doc.createElement("div");
      const quiet = notice.button?.quiet; // one line, but for `whole`; the code view says it in a place of its own
      if (quiet) row.className = `notice-quiet${notice.button.whole ? " notice-whole" : ""}${/\/agent\/changes\//.test(notice.button.call || "") ? " notice-run" : ""}`; // the list "Changes" says a run itself
      row.style.cssText =
        "display:flex;flex-wrap:wrap;gap:8px 12px;align-items:flex-start;padding:10px 14px;border-radius:8px;background:#222;color:#fff;" +
        "border:1px solid #e0a030;font-size:13px;line-height:1.45;overflow-wrap:anywhere;";
      if (quiet) row.style.cssText = "";
      const text = doc.createElement("span");
      text.style.cssText = `flex:1 1 ${notice.button?.button ? 250 : 190}px;min-width:0;`; // on a phone two buttons go below the text
      if (quiet) [text.style.cssText, text.title] = ["", notice.text];
      text.textContent = notice.text;
      const button = doc.createElement("button");
      button.type = "button";
      button.textContent = notice.button?.close_button || "Close";
      button.onclick = () => {
        closed.add(notice.text);
        notice.button?.close?.(); // the reason itself goes with it
        shown = shown.filter((n) => n !== notice);
        render();
      };
      row.append(text, button);
      if (notice.button?.button) {
        const act = doc.createElement("button");
        act.type = "button";
        act.textContent = notice.button.button;
        act.onclick = () => {
          act.disabled = true;
          Promise.resolve(notice.button.run()).catch(() => { act.disabled = false; });
        };
        row.append(act);
      }
      if (notice.button?.more) {
        const more = doc.createElement("button");
        more.type = "button";
        more.textContent = "Each file";
        more.onclick = notice.button.more;
        row.append(more);
      }
      return row;
    }));
    room();
    if (at < 0) return;
    // The keyboard was on a button here. It stays with the same notice, or goes on to the next one.
    const same = shown.findIndex((n) => n.text === words);
    box.children[same >= 0 ? same : Math.min(at, shown.length - 1)].children[1].focus(); // Close, not the button that does something
  }

  /**
   * Something happened just now. The same words again, for example after they were closed, are news.
   * `about`: what it is about; newer news about the same takes the place of the older.
   */
  function add(text, about = "", button = null) {
    const words = String(text || "").trim();
    if (!words) return;
    closed.delete(words);
    if (!button && shown.some((n) => n.text === words)) return;
    shown = [...shown.filter((n) => !about || n.about !== about), { text: words, standing: false, about, ...(button ? { button } : {}) }].slice(-MOST);
    render();
  }

  /** What holds at the moment, from the state. It goes by itself when it does not hold any more. */
  function setStanding(texts, buttons = []) {
    const withButton = buttons.filter((b) => b?.text && !closed.has(b.text)).map((b) => ({ text: b.text, standing: true, button: b }));
    const now = [...new Set((texts || []).map((t) => String(t || "").trim()).filter(Boolean))];
    for (const t of closed) if (!now.includes(t) && !buttons.some((b) => b?.text === t)) closed.delete(t);
    const next = [
      ...withButton,
      ...now.filter((t) => !closed.has(t)).map((text) => ({ text, standing: true })),
      ...shown.filter((n) => !n.standing && !now.includes(n.text)),
    ];
    if (JSON.stringify(next) === JSON.stringify(shown)) return;
    shown = next;
    render();
  }

  function drop(about) {
    shown = shown.filter((n) => n.about !== about);
    render();
  }

  return { add, drop, setStanding };
}

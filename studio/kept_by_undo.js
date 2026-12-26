/**
 * "Kept by Undo": every text that Undo took away or wrote over. Each can be brought back alone, saved somewhere else, or deleted.
 *
 * One list for both pages. `call(address, body)` asks the server with the person's token (no body: GET) and gives the answer or
 * throws; `fetchText(address)` gives the bytes; `say(text, isError)` is the page's short message.
 */

export function sizeOf(bytes) {
  if (bytes < 1000) return `${bytes} bytes`;
  for (const unit of ["kB", "MB", "GB"]) {
    bytes /= 1000;
    if (bytes < 1000 || unit === "GB") return `${bytes < 10 ? bytes.toFixed(1) : Math.round(bytes)} ${unit}`;
  }
}

const when = (s) => (s ? new Date(s * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "");

export function make(doc, tag, text = "", style = "") {
  const el = doc.createElement(tag);
  el.textContent = text;
  el.style.cssText = style;
  return el;
}

export function button(doc, text, act) {
  const b = make(doc, "button", text, "min-height:44px;min-width:44px;");
  b.type = "button";
  b.className = "btn btn-sm";
  b.onclick = act;
  return b;
}

/** A second press is needed: here, and where a file is forgotten (`forget_file.js`), a text is gone afterwards. */
export function sureButton(doc, text, sure, act) {
  const b = button(doc, text, () => {
    if (b.textContent === sure) return act();
    b.textContent = sure;
    setTimeout(() => { b.textContent = text; }, 5000);
  });
  return b;
}

/** The line in the settings: how much there is, and what can be done with it. */
export async function mountKept(host, { call, fetchText, say, changed = () => {} }) {
  const doc = host.ownerDocument;
  const kept = await call("/api/studio/undo/kept");
  const n = kept.files.length;
  const words = make(doc, "div", "", "flex:1 1 220px;min-width:0;");
  words.append(
    make(doc, "div", "Kept by Undo", "font-weight:600;"),
    make(doc, "div", n || kept.size
      ? `${n} ${n === 1 ? "text" : "texts"}, ${sizeOf(kept.size)} on the disk. What Undo takes away or writes over stays here until you delete it.`
      : "Nothing yet. What Undo takes away or writes over is kept here.", "font-size:13px;opacity:.85;"),
  );
  const row = make(doc, "div", "", "display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 0;");
  row.append(words);
  const again = () => { changed(); return mountKept(host, { call, fetchText, say, changed }); };
  if (n) row.append(button(doc, "Show", () => openKept({ call, fetchText, say, changed: again }, doc)));
  if (n || kept.size) {
    row.append(sureButton(doc, "Empty it", `Delete ${n === 1 ? "this text" : `all ${n}`} for good`, () =>
      call("/api/studio/undo/kept/empty", {}).then(() => say("Emptied")).catch((e) => say(e.message, true)).then(again)));
  }
  host.replaceChildren(row);
}

/** The list itself. */
export async function openKept({ call, fetchText, say, changed = () => {} }, doc = document) {
  doc.getElementById("kept-by-undo")?.remove();
  const box = doc.createElement("dialog");
  box.id = "kept-by-undo";
  box.setAttribute("aria-label", "Kept by Undo");
  box.style.cssText = "width:min(720px,calc(100vw - 24px));max-width:none;max-height:85vh;padding:0;border-radius:10px;border:1px solid #888;box-sizing:border-box;";
  const head = make(doc, "div", "", "display:flex;gap:8px;align-items:center;padding:10px 14px;position:sticky;top:0;background:inherit;");
  head.append(make(doc, "strong", "Kept by Undo", "flex:1;"), button(doc, "Close", () => box.close()));
  const list = make(doc, "div", "", "padding:0 14px 14px;overflow-wrap:anywhere;");
  box.append(head, list);
  box.addEventListener("close", () => box.remove());
  doc.body.append(box);
  box.showModal();

  async function fill() {
    const { files } = await call("/api/studio/undo/kept");
    const act = (address, id, done) => call(address, { id }).then((r) => say(r.text || done), (e) => say(e.message, true)).then(() => { changed(); return fill(); });
    list.replaceChildren(...(files.length ? files.map((f) => {
      const row = make(doc, "div", "", "display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 0;border-top:1px solid #8886;");
      const words = make(doc, "div", "", "flex:1 1 240px;min-width:0;");
      words.append(
        make(doc, "div", f.path, "font-weight:600;"),
        make(doc, "div", `${sizeOf(f.size)}${f.saved ? `, saved ${when(f.saved)}` : ""}`, "font-size:13px;"),
        make(doc, "div", `${f.why}, ${when(f.ts)}${f.stands ? ". The file has this text now." : ""}`, "font-size:13px;opacity:.8;"),
      );
      row.append(words);
      if (!f.stands) row.append(button(doc, "Bring it back", () => act("/api/studio/undo/kept/back", f.id, "Back")));
      row.append(
        button(doc, "Download", async () => {
          try {
            const a = doc.createElement("a");
            a.href = URL.createObjectURL(new Blob([await fetchText(`/api/studio/undo/kept/text?id=${f.id}`)]));
            a.download = f.path.split("/").pop();
            a.click();
            setTimeout(() => URL.revokeObjectURL(a.href), 60000);
          } catch (e) { say(e.message, true); }
        }),
        sureButton(doc, "Delete", "Delete for good", () => act("/api/studio/undo/kept/delete", f.id, "Deleted")),
      );
      return row;
    }) : [make(doc, "p", "Nothing is kept.")]));
  }
  await fill().catch((e) => say(e.message, true));
}

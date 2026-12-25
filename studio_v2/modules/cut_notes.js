/**
 * Below the list of bricks: files with a cut, with one button to take it back, and files that wait because the place of a
 * cut cannot be found any more.
 */

export function showCutNotes(cuts, act, doc = document) {
  const list = doc.getElementById("slot-brick-list");
  let box = doc.getElementById("cut-notes");
  const notes = [
    ...(cuts?.followed || []).map((f) => ({
      text: f.text,
      buttons: [["Show the model these lines again", "put_back", { cut_ids: f.ids }]],
    })),
    ...(cuts?.kept || []).map((f) => ({ text: f.text, buttons: [["Put back", "put_back", { cut_ids: f.ids }]] })),
    ...(cuts?.waiting || []).map((w) => {
      const answer = (cut, choice) => ["decide", { path: w.file, seen_hash: w.seen_hash, choice, cut }];
      const one = w.found?.[0]?.id || "";
      const again = " To cut it anew, mark the passage in the editor and press Hide from the model.";
      return {
        text: `${w.file} is not loaded: ${w.damage || w.reason}.${w.damage || !one ? "" : again}`,
        buttons: [
          ...(w.choices?.load_anyway ? [["Load it as it is", ...answer(one, "load_anyway")]] : []),
          ...(w.choices?.not_needed ? [["This cut is no longer needed", ...answer(one, "not_needed")]] : []),
        ],
      };
    }),
  ];
  if (!list || !notes.length) {
    box?.remove();
    return;
  }
  if (!box) {
    box = doc.createElement("div");
    box.id = "cut-notes";
    list.after(box);
  }
  box.replaceChildren(...notes.map((note) => {
    const row = doc.createElement("div");
    row.className = "brick-item";
    row.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;align-items:center;";
    const text = doc.createElement("span");
    text.style.cssText = "flex:1 1 220px;overflow-wrap:anywhere;";
    text.textContent = note.text;
    row.append(text, ...note.buttons.map(([label, what, body]) => {
      const button = doc.createElement("button");
      button.type = "button";
      button.className = "btn btn-ghost btn-sm";
      button.textContent = label;
      button.onclick = () => {
        button.disabled = true;
        Promise.resolve(act(what, body)).catch(() => {}).finally(() => { button.disabled = false; });
      };
      return button;
    }));
    return row;
  }));
}

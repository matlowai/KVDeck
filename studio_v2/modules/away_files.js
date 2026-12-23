/**
 * Loaded files that are not on disk now, for example because another Git branch is open. They stand greyed below the list of
 * bricks, the model does not get them, and they come back by themselves.
 */

export function showAwayFiles(files, takeOff, doc = document) {
  const list = doc.getElementById("slot-brick-list");
  let box = doc.getElementById("away-files");
  if (!list || !files?.length) {
    box?.remove();
    return;
  }
  if (!box) {
    box = doc.createElement("div");
    box.id = "away-files";
    list.after(box);
  }
  box.replaceChildren(...files.map((f) => {
    const row = doc.createElement("div");
    row.className = "brick-item";
    row.style.cssText = "opacity:.6;display:flex;gap:8px;align-items:center;";
    const text = doc.createElement("span");
    text.style.cssText = "flex:1;overflow-wrap:anywhere;";
    text.textContent = `${f.file} · not on disk now · comes back as number ${f.place}`;
    const button = doc.createElement("button");
    button.type = "button";
    button.className = "btn btn-ghost btn-sm";
    button.textContent = "Take off";
    button.onclick = () => takeOff(f.file);
    row.append(text, button);
    return row;
  }));
}

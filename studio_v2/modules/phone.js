/**
 * KVDeck Studio v2: what a phone needs and CSS alone cannot do.
 *
 * The looks are in styles/phone.css. Here: one bar on top that names the page, a tap beside the side menu closes
 * it, long tool rows fold into a sheet, and the back gesture closes what is open instead of leaving the page.
 */

/** The same words as in the @media rules. A phone lying on its side is wide, but not high. */
export const PHONE = "(max-width: 768px), (max-height: 480px) and (pointer: coarse)";
export const isPhone = () => Boolean(globalThis.matchMedia?.(PHONE).matches);

/**
 * Tool rows. A row with `data-fold-bar="Name"` keeps what a person needs all the time. Everything in it with
 * `data-fold` moves into a sheet behind one button while the screen is a phone, and back when it is not.
 */
export function foldBar(bar, phone, doc = globalThis.document) {
  let fold = bar.foldedTools;
  if (!fold) {
    const button = doc.createElement("button");
    button.type = "button";
    button.className = "btn btn-xs phone-tools-btn";
    button.dataset.phoneTools = "";
    button.textContent = "⋯";
    button.setAttribute("aria-label", bar.dataset.foldBar || "More tools");
    button.setAttribute("aria-haspopup", "dialog");
    const sheet = doc.createElement("dialog");
    sheet.className = "phone-sheet";
    sheet.tabIndex = -1; // the sheet itself gets the focus, not its first button
    sheet.setAttribute("aria-label", bar.dataset.foldBar || "More tools");
    const head = doc.createElement("div");
    head.className = "phone-sheet-head";
    head.textContent = bar.dataset.foldBar || "More tools";
    const close = doc.createElement("button");
    close.type = "button";
    close.className = "phone-sheet-close";
    close.textContent = "✕";
    close.setAttribute("aria-label", "Close");
    head.append(close);
    const body = doc.createElement("div");
    body.className = "phone-sheet-body";
    sheet.append(head, body);
    button.addEventListener("click", () => { sheet.showModal(); sheet.focus(); });
    // Beside the sheet, or a button in it that did its work: the sheet goes. A picker stays open.
    sheet.addEventListener("click", (ev) => {
      if (ev.target === sheet || ev.target.closest("button")) sheet.close();
    });
    const items = [...bar.querySelectorAll("[data-fold]")].map((el) => ({ el, place: doc.createComment("folded") }));
    fold = bar.foldedTools = { button, sheet, body, items, inside: false };
  }
  if (phone === fold.inside) return fold;
  fold.inside = phone;
  if (phone) {
    for (const { el, place } of fold.items) {
      el.replaceWith(place);
      fold.body.append(el);
    }
    bar.append(fold.button, fold.sheet);
  } else {
    fold.sheet.close?.();
    for (const { el, place } of fold.items) place.replaceWith(el);
    fold.button.remove();
    fold.sheet.remove();
  }
  return fold;
}

export function startPhone(doc = globalThis.document) {
  const $ = (id) => doc.getElementById(id);
  const query = globalThis.matchMedia?.(PHONE);
  const canvas = doc.querySelector(".canvas");
  if (!query || !canvas) return;

  // ---- the bar on top ----
  const bar = doc.createElement("div");
  bar.className = "phone-bar";
  bar.setAttribute("aria-hidden", "true"); // the heading itself is still read out
  canvas.prepend(bar);
  const nameBar = () => {
    const door = doc.querySelector(".door-view.is-active");
    const name = door && !["door-chat", "door-workspace"].includes(door.id)
      ? door.querySelector(".page-title")?.textContent || door.getAttribute("aria-label") || "" : "";
    bar.textContent = name;
    bar.classList.toggle("is-on", Boolean(name));
  };
  const doors = new MutationObserver(nameBar);
  doc.querySelectorAll(".door-view").forEach((d) => doors.observe(d, { attributes: true, attributeFilter: ["class"] }));
  nameBar();

  // ---- the side menu ----
  const scrim = doc.createElement("div");
  scrim.className = "phone-scrim";
  scrim.addEventListener("click", () => $("btn-sidebar-collapse")?.click());
  $("sidebar")?.after(scrim);
  $("nav-more")?.addEventListener("click", () => {
    if (isPhone()) requestAnimationFrame(() => $("sidebar-more-flyout")?.scrollIntoView({ block: "nearest" }));
  });

  // ---- tool rows of a workspace ----
  const stage = $("workspace-skin-host");
  const foldAll = () => stage?.querySelectorAll("[data-fold-bar]").forEach((b) => foldBar(b, isPhone(), doc));
  if (stage) new MutationObserver(() => { foldAll(); watchFile(); }).observe(stage, { childList: true });
  query.addEventListener("change", foldAll);

  // A tool pressed while writing leaves the writing place focused. Otherwise the keyboard goes, the rows that
  // were hidden come back between press and release, and the press lands on something else (Save did nothing).
  stage?.addEventListener("mousedown", (ev) => {
    const writing = doc.activeElement?.matches("textarea, input, .cm-content") && stage.contains(doc.activeElement);
    if (writing && isPhone() && ev.target.closest("button")) ev.preventDefault();
  });

  // ---- files: a list first, then the file ----
  const files = $("workspace-files-drawer");
  const hideFiles = () => { if (isPhone()) files?.classList.add("is-hidden"); };
  let named = null;
  function watchFile() { // whoever opened it: the list, the palette or the agent
    const name = stage.querySelector("#ide-filepath");
    if (!name || name === named) return;
    named = name;
    let before = name.textContent;
    new MutationObserver(() => {
      if (name.textContent !== before && !/^No file/.test(name.textContent)) hideFiles();
      before = name.textContent;
    }).observe(name, { childList: true, characterData: true, subtree: true });
  }
  $("workspace-files-list")?.addEventListener("click", (ev) => { if (ev.target.closest("[data-ws-open-file]") && !ev.target.closest("button")) hideFiles(); });
  $("workspace-stage-tabs")?.addEventListener("click", hideFiles);

  // ---- the chosen tab of a row that scrolls sideways stays in sight ----
  doc.addEventListener("click", (ev) => {
    const row = ev.target.closest?.(".workspace-stage-tabs, .settings-rail");
    if (row && isPhone()) setTimeout(() => row.querySelector(".is-active")?.scrollIntoView({ inline: "center", block: "nearest" }), 60);
  }, true); // before the row is drawn anew

  // ---- a keyboard that covers the page instead of making it smaller (Safari) ----
  const view = globalThis.visualViewport;
  view?.addEventListener("resize", () => {
    const covered = isPhone() && view.scale === 1 && globalThis.innerHeight - view.height > 120;
    if (covered) doc.documentElement.style.setProperty("--app-h", `${Math.round(view.height)}px`);
    else doc.documentElement.style.removeProperty("--app-h");
  });

  // ---- the back gesture closes the topmost thing that is open ----
  if (!globalThis.CloseWatcher) return;
  const layers = [
    { el: $("workspace-chat-drawer"), open: (e) => !e.classList.contains("is-hidden"), close: () => $("btn-workspace-chat-close")?.click() },
    { el: files, open: (e) => !e.classList.contains("is-hidden"), close: () => files.classList.add("is-hidden") },
    { el: $("sidebar"), open: (e) => !e.classList.contains("is-collapsed"), close: () => $("btn-sidebar-collapse")?.click() },
    { el: $("settings-modal-backdrop"), open: (e) => !e.classList.contains("is-hidden"), close: () => $("btn-settings-close")?.click() },
  ].filter((l) => l.el);
  for (const layer of layers) {
    let watcher = null;
    const look = () => {
      const open = isPhone() && layer.open(layer.el);
      if (open && !watcher) {
        try { watcher = new CloseWatcher(); } catch { return; }
        watcher.onclose = () => { watcher = null; if (layer.open(layer.el)) layer.close(); };
      } else if (!open && watcher) {
        const w = watcher;
        watcher = null;
        w.onclose = null;
        w.destroy();
      }
    };
    new MutationObserver(look).observe(layer.el, { attributes: true, attributeFilter: ["class"] });
    look();
  }
}

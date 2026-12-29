/** One question with its answers as buttons. Resolves with the value of the button, or null for Escape. The first answer is the usual one. */
export function ask(text, answers) {
  return new Promise((resolve) => {
    const box = document.createElement("dialog");
    box.className = "ask-dialog";
    const line = document.createElement("p");
    line.textContent = text;
    line.id = "ask-text";
    box.setAttribute("aria-labelledby", line.id);
    const row = document.createElement("div");
    row.append(...answers.map(([label, value], i) => {
      const b = Object.assign(document.createElement("button"), { type: "button", className: `btn btn-sm ${i ? "btn-secondary" : "btn-primary"}`, textContent: label });
      b.addEventListener("click", () => box.close(resolve(value)));
      return b;
    }));
    box.append(line, row);
    box.addEventListener("close", () => { box.remove(); resolve(null); });
    document.body.append(box);
    box.showModal();
  });
}

/**
 * A name, with the part from `from` to `to` marked. `run(name)`: does it; if it throws, the reason stands below the field and the window stays, so that
 * nothing has to be typed again. Resolves when it is closed, whichever way.
 */
export function askName({ text, value, from, to, button, run }) {
  return new Promise((resolve) => {
    const make = (tag, more) => Object.assign(document.createElement(tag), more);
    const box = make("dialog", { className: "ask-dialog ask-name" });
    const label = make("label", { textContent: text, htmlFor: "ask-name" });
    const field = make("input", { id: "ask-name", type: "text", className: "input", value, autocomplete: "off", spellcheck: false });
    field.setAttribute("autocapitalize", "off");
    field.setAttribute("aria-describedby", "ask-why");
    const why = make("p", { id: "ask-why", className: "ask-why" });
    why.setAttribute("role", "alert");
    const form = make("form", { method: "dialog" });
    const row = make("div", {});
    const go = make("button", { type: "submit", className: "btn btn-sm btn-primary", textContent: button });
    const no = make("button", { type: "button", className: "btn btn-sm btn-secondary", textContent: "Cancel" });
    no.addEventListener("click", () => box.close());
    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (go.disabled) return;
      go.disabled = true; // twice Enter is one rename
      try {
        await run(field.value.trim());
        box.close();
      } catch (err) {
        why.textContent = err.message;
        field.focus();
      }
      go.disabled = false;
    });
    row.append(go, no);
    form.append(label, field, why, row);
    box.append(form);
    box.addEventListener("close", () => { box.remove(); resolve(); });
    document.body.append(box);
    box.showModal();
    field.focus();
    field.setSelectionRange(from, to);
  });
}

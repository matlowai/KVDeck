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

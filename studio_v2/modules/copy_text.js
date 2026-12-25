import { showToast } from "./utils.js";

/** Copy, and say whether it worked: over http from another computer a browser gives a page no clipboard, and then only the old way is left. */
export async function copyText(text) {
  let done = true;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const box = Object.assign(document.createElement("textarea"), { value: text, style: "position:fixed;opacity:0" });
    document.body.append(box);
    box.select();
    done = document.execCommand("copy");
    box.remove();
  }
  showToast(done ? "Copied" : "The browser does not allow it here. Mark the text and copy it.");
}

/** The button at a piece of code in an answer. */
export function copyCodeOf(target) {
  const code = target.closest("[data-copy-code]")?.closest(".ans-code").querySelector("code");
  if (code) copyText(code.textContent);
}

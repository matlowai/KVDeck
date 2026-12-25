/** The line below the setting "Remember which files were needed": how much there is, and the button that empties it. */

import { requestJson } from "./api_client.js";
import { showToast } from "./utils.js";

/** "" if there is nothing to say. */
export function recordLine(now) {
  if (now?.trouble) return now.trouble;
  if (!now?.lines) return "";
  const since = new Date(now.since * 1000).toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric" });
  const size = now.bytes < 1e6 ? `${Math.ceil(now.bytes / 1e3)} kB` : `${(now.bytes / 1e6).toFixed(1)} MB`;
  return `${now.lines.toLocaleString("en-US")} ${now.lines === 1 ? "question" : "questions"} since ${since}, ${size}.`;
}

export async function showRecord(row, doc = document) {
  if (!row) return;
  const draw = (now) => {
    const text = recordLine(now);
    row.replaceChildren();
    row.hidden = !text;
    if (!text) return;
    row.append(Object.assign(doc.createElement("div"), { className: "setting-row-desc", textContent: text }));
    if (!now.lines) return;
    row.append(Object.assign(doc.createElement("button"), {
      type: "button", className: "btn btn-secondary btn-sm", textContent: "Empty it",
      onclick: async () => {
        try {
          draw(await requestJson("/api/studio/record/empty", { method: "PUT", body: {} }));
          showToast("Emptied");
        } catch (err) {
          showToast(`Not emptied: ${err.message}`, true);
        }
      },
    }));
  };
  try {
    draw(await requestJson("/api/studio/record"));
  } catch {
    row.hidden = true;
  }
}

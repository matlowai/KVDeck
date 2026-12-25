/**
 * The conversation beside the code. It is the same one, not a second: its part of the page (messages, questions of the agent, the field with
 * its menus) moves over while a workspace is open with the chat, and back again. So everything that the chat can do works there too.
 */
import { isPhone } from "./phone.js";

const OPEN = "kvdeck_v2_chat_beside";
const WIDTH = "kvdeck_v2_chat_beside_width";
const ROOMY = 1200; // px: below it the tree, the code and the chat do not stand side by side with 80 letters of code between them

export function createChatBeside({ inWorkspace, moved = () => {} }) {
  const $ = (id) => document.getElementById(id);
  const side = () => $("workspace-chat-drawer");
  const inSight = () => inWorkspace() && Boolean(side()) && !side().classList.contains("is-hidden");

  function place() {
    const stage = $("chat-stage");
    const beside = inSight();
    const home = beside ? side() : $("chat-workspace-split");
    if (!stage || !home || stage.parentElement === home) return;
    const list = $("chat-messages");
    const down = list.scrollHeight - list.scrollTop - list.clientHeight < 40;
    const [at, focus] = [list.scrollTop, stage.contains(document.activeElement) ? document.activeElement : null];
    if (beside) home.append(stage);
    else home.prepend(stage);
    list.scrollTop = down ? list.scrollHeight : at;
    focus?.focus();
    moved();
  }

  function toggle(on = side()?.classList.contains("is-hidden")) {
    side()?.classList.toggle("is-hidden", !on);
    $("btn-workspace-chat-drawer")?.setAttribute("aria-expanded", String(on));
    if (!isPhone()) localStorage.setItem(OPEN, on ? "1" : "0"); // there it covers the code, so it is opened each time
    place();
    if (on && inWorkspace() && !isPhone()) $("chat-input")?.focus();
  }

  function wire() {
    const kept = localStorage.getItem(OPEN);
    const on = !isPhone() && (kept ? kept === "1" : window.innerWidth >= ROOMY);
    side()?.classList.toggle("is-hidden", !on);
    $("btn-workspace-chat-drawer")?.setAttribute("aria-expanded", String(on));
    const set = (px) => {
      const wide = Math.max(300, Math.min(px, window.innerWidth * 0.6)); // the field with its buttons needs 300
      side().style.width = `${wide}px`;
      localStorage.setItem(WIDTH, String(Math.round(wide)));
    };
    if (Number(localStorage.getItem(WIDTH)) && !isPhone()) side().style.width = `${localStorage.getItem(WIDTH)}px`;
    const bar = $("chat-side-resizer");
    bar?.addEventListener("pointerdown", (ev) => {
      const [from, wide] = [ev.clientX, side().offsetWidth];
      bar.setPointerCapture(ev.pointerId);
      const move = (e) => set(wide + from - e.clientX);
      bar.addEventListener("pointermove", move);
      bar.addEventListener("pointerup", () => bar.removeEventListener("pointermove", move), { once: true });
    });
    bar?.addEventListener("keydown", (ev) => {
      const by = { ArrowLeft: 24, ArrowRight: -24 }[ev.key];
      if (by) { ev.preventDefault(); set(side().offsetWidth + by); }
    });
    place();
  }
  return { place, toggle, wire, inSight };
}

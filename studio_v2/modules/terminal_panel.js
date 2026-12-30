/**
 * The panel below the editor: terminals, and the output of the commands that agents ran. The shells belong to KVDeck (terminals.py): a
 * reload finds them again. One stream brings the output of all of them, only as long as the panel is in sight.
 */
import { requestJson, requestStream } from "./api_client.js";
import { ask } from "./ask.js";
import { escapeHtml, showToast } from "./utils.js";

const XTERM = "../vendor/xterm.js";
const AT = "/api/studio/terminals";
const HIGH = "kvdeck_v2_terminal_height";
const KEYS = [["Ctrl+C", "\x03"], ["Tab", "\t"], ["Esc", "\x1b"], ["↑", "\x1b[A"], ["↓", "\x1b[B"], ["←", "\x1b[D"], ["→", "\x1b[C"]]; // a phone's keyboard has none of them

const post = (what, body = {}) => requestJson(`${AT}/${what}`, { method: "POST", body });
const say = (err) => showToast(err.message, true);

/** The colours of the theme for the sixteen of a terminal. */
export function terminalColours(read) {
  const [bg, fg, dim, red, green, yellow, blue, magenta, cyan] = ["--surface", "--text-1", "--text-3", "--red", "--emerald", "--amber", "--blue", "--indigo", "--sky"].map((n) => read(n) || undefined);
  return {
    background: bg, foreground: fg, cursor: fg, cursorAccent: bg, selectionBackground: blue && `color-mix(in srgb, ${blue} 35%, transparent)`,
    red, green, yellow, blue, magenta, cyan, brightRed: red, brightGreen: green, brightYellow: yellow, brightBlue: blue, brightMagenta: magenta, brightCyan: cyan, brightBlack: dim,
  };
}

/** What is typed goes in one request after the other, so that nothing arrives in the wrong order. */
export function createTyping(send) {
  let waiting = "";
  let under = false;
  return async function type(text) {
    waiting += text;
    if (under) return;
    under = true;
    try {
      while (waiting) {
        const now = waiting;
        waiting = "";
        await send(now);
      }
    } catch (err) {
      waiting = "";
      say(err);
    } finally {
      under = false;
    }
  };
}

/** Terminals in which a program has ended: the shell waits for a line again. */
export const justEnded = (before, now) => now.filter((t) => !t.runs && before.some((b) => b.id === t.id && b.runs)).map((t) => t.id);

/** `over()`: a command of a terminal is over, and it may have changed files. */
export function createTerminalPanel({ store = globalThis.localStorage, over = () => {} } = {}) {
  const $ = (id) => document.getElementById(id);
  const mine = new Map(); // id -> {term, fit, host, type}
  const coming = new Map(); // id -> a promise for that: xterm.js is loaded with the first one
  let list = []; // as the server tells it
  let outputs = [];
  let place = { output: 0 };
  let active = ""; // the id of a terminal, or "output"
  let open = false;
  let types = true;
  let stream = null;
  let why = "";
  let more = false;
  let xterm = null;
  let wanted = false; // the panel was opened to type: a first terminal is made if there is none

  const panel = () => $("workspace-bottom");
  const inSight = () => open && document.visibilityState !== "hidden" && Boolean(panel()?.offsetParent);

  function tabs() {
    const host = $("terminal-tabs");
    if (!host) return;
    const at = host.scrollLeft;
    host.innerHTML = [...list.map((t) => {
      const who = t.by ? `<span class="code-tab-from">${escapeHtml(t.by)}</span>` : "";
      const typed = t.typed_by ? ` Typed by ${t.typed_by}, ${new Date(t.typed_at * 1000).toTimeString().slice(0, 5)}` : "";
      return `<div class="ws-tab code-tab${t.id === active ? " is-active" : ""}" role="tab" tabindex="${t.id === active ? 0 : -1}" aria-selected="${t.id === active}" data-term="${t.id}" title="${escapeHtml(`${t.runs || t.name}${typed}`)}">
        <span class="code-tab-name">${escapeHtml(t.runs ? `${t.name}: ${t.runs}` : t.name)}</span>${who}${types ? `<button type="button" class="code-tab-close" data-term-close="${t.id}" tabindex="-1" aria-label="End ${escapeHtml(t.name)}" title="End this terminal"><span class="code-tab-x">×</span></button>` : ""}</div>`;
    }), `<div class="ws-tab code-tab${active === "output" ? " is-active" : ""}" role="tab" tabindex="${active === "output" ? 0 : -1}" aria-selected="${active === "output"}" data-term="output" title="Commands that agents ran, and what they printed"><span class="code-tab-name">Output</span></div>`].join("");
    host.scrollLeft = at;
    $("btn-terminal-new").hidden = !types || Boolean(why);
    const t = list.find((x) => x.id === active);
    const line = $("terminal-said");
    line.textContent = why || (!types ? "You are at another computer, or came through a proxy: you can read along here. To type, open KVDeck at 127.0.0.1 on the computer on which it runs; there the settings can also allow typing from elsewhere." : t?.typed_by ? `Typed by ${t.typed_by}, ${new Date(t.typed_at * 1000).toTimeString().slice(0, 5)}` : "");
    line.hidden = !line.textContent;
  }

  function drawOutput() {
    const host = $("terminal-output");
    if (!host || active !== "output") return;
    const down = host.scrollHeight - host.scrollTop - host.clientHeight < 40;
    host.innerHTML = outputs.length ? outputs.map((o) => `<details class="output-one"${o === outputs.at(-1) ? " open" : ""}><summary><span class="output-exit ${o.failed ?? o.exit ? "is-bad" : "is-good"}">${o.exit ? `ended with ${o.exit}` : "done"}${o.exit_of ? ` (${escapeHtml(o.exit_of)})` : ""}</span> <code>${escapeHtml(o.command)}</code>
      <span class="code-tab-from">${escapeHtml(o.who || "KVDeck's agent")}, ${new Date(o.ts * 1000).toTimeString().slice(0, 5)}</span></summary><pre>${escapeHtml(o.text || "(it printed nothing)")}</pre></details>`).join("")
      : '<div class="change-none">When an agent runs a command, it stands here with what it printed.</div>';
    if (down) host.scrollTop = host.scrollHeight;
  }

  function make(id) {
    if (!coming.has(id)) coming.set(id, build(id));
    return coming.get(id);
  }
  async function build(id) {
    const one = {};
    if (!xterm) {
      document.head.append(Object.assign(document.createElement("link"), { rel: "stylesheet", href: new URL("../vendor/xterm.css", import.meta.url).href }));
      xterm = import(XTERM);
    }
    const { Terminal, FitAddon, WebLinksAddon } = await xterm;
    const css = getComputedStyle(document.documentElement);
    one.host = Object.assign(document.createElement("div"), { className: "terminal-one is-away" });
    $("terminal-body").append(one.host);
    const as = list.find((t) => t.id === id); // what comes back was written for this width and height
    one.term = new Terminal({
      cols: as?.cols || 80, rows: as?.rows || 24,
      fontFamily: css.getPropertyValue("--font-mono").trim() || "monospace", fontSize: 13, scrollback: 10000, disableStdin: !types, // lines; the shell's own output is kept by size (the setting)
      theme: terminalColours((n) => css.getPropertyValue(n).trim()), screenReaderMode: store?.getItem?.("kvdeck_v2_sr_passthrough") === "1",
      linkHandler: { activate: (ev, uri) => follow(ev, uri) },
    });
    one.fit = new FitAddon();
    one.term.loadAddon(one.fit);
    one.term.loadAddon(new WebLinksAddon(follow));
    one.term.open(one.host);
    const type = createTyping((text) => post("type", { id, text }));
    one.type = (text) => {
      if (one.old) return;
      type(text);
      // Of a longer command the end is told (`justEnded`). KVDeck looks 0.3 seconds after the line whether one runs, so after 0.5 that is known here
      if (text.includes("\r")) setTimeout(() => list.find((t) => t.id === id)?.runs || over(), 500);
    }; // a program had asked the terminal something (vim does): xterm.js would answer again, at the prompt
    one.term.onData(one.type);
    one.term.onBinary(one.type);
    one.term.onResize(({ cols, rows }) => types && post("size", { id, cols, rows }).catch(() => {}));
    one.term.textarea.addEventListener("focus", () => { // a phone may have made it narrow: who begins to type gets their own width back
      const t = list.find((x) => x.id === id);
      if (types && t && (t.cols !== one.term.cols || t.rows !== one.term.rows)) post("size", { id, cols: one.term.cols, rows: one.term.rows }).catch(() => {});
    });
    one.term.attachCustomKeyEventHandler((ev) => {
      const ctrl = (ev.ctrlKey || ev.metaKey) && !ev.altKey;
      const key = ev.key.toLowerCase();
      if (ctrl && ev.code === "Backquote") return false; // goes on to the page: the panel closes
      ev.stopPropagation(); // every other key belongs to the shell, also those that xterm.js leaves alone
      if (ev.ctrlKey && !ev.altKey && key === "/") { // the page's settings. In a terminal it is the undo of the line
        if (ev.type === "keydown") one.type("\x1f");
        ev.preventDefault();
        return false;
      }
      if (ctrl && key === "v") return false; // the browser pastes
      if (ctrl && key === "c" && (ev.shiftKey || one.term.hasSelection())) { // without a selection it is the key that stops a program
        if (ev.type === "keydown" && one.term.hasSelection()) {
          navigator.clipboard?.writeText(one.term.getSelection()).catch(say);
          one.term.clearSelection();
        }
        ev.preventDefault();
        return false;
      }
      return true;
    });
    mine.set(id, one);
    return one;
  }
  /** Only with Ctrl, and never without showing the true address: the words of a link are chosen by the program that prints it. */
  async function follow(ev, uri) {
    if (!(ev.ctrlKey || ev.metaKey)) return;
    if (!/^https?:\/\//.test(uri)) return;
    if (await ask(`Open ${uri}?`, [["Open", true], ["Cancel", null]])) window.open(uri, "_blank", "noopener,noreferrer");
  }

  async function show(id, focus = false) {
    active = id;
    tabs();
    $("terminal-tabs")?.querySelector(".is-active")?.scrollIntoView({ block: "nearest", inline: "nearest" });
    const one = id === "output" ? null : await make(id);
    if (active !== id) return;
    for (const [other, m] of mine) m.host.classList.toggle("is-away", other !== id);
    $("terminal-output")?.classList.toggle("is-hidden", id !== "output");
    if (!one) return drawOutput();
    measure();
    if (focus) one.term.focus();
  }
  function measure() {
    const one = mine.get(active);
    if (!one?.term || !inSight()) return;
    const t = list.find((x) => x.id === active);
    if (types) one.fit.fit();
    else if (t) one.term.resize(t.cols, t.rows); // who only reads does not change the width for the others
  }

  /** A promise where the line takes time: a terminal shows it. */
  function hear(line) {
    const got = JSON.parse(line);
    if ("types" in got) {
      [types, why] = [got.types, got.why];
      if (why && active !== "output") show("output");
    } else if (got.terminals) {
      const ended = justEnded(list, got.terminals);
      list = got.terminals;
      if (ended.length) over();
      for (const [id, m] of mine) if (!list.some((t) => t.id === id)) { m.term.dispose(); m.host.remove(); mine.delete(id); coming.delete(id); delete place[id]; }
      if (!list.some((t) => t.id === active) && active !== "output") active = "";
      if (!list.length && wanted && types && !why) begin();
      else if (!active) show(list.at(-1)?.id || "output", wanted);
      wanted = false;
      tabs();
      measure();
    } else if (got.more) {
      more = true;
    } else if (got.output) {
      outputs.push(got.output);
      place.output = got.output.n;
      drawOutput();
    } else if (got.data) {
      place[got.id] = got.to;
      const data = Uint8Array.from(atob(got.data), (c) => c.charCodeAt(0));
      return make(got.id).then((one) => new Promise((shown) => {
        if (got.anew) one.term.reset(); // some of it is not kept any more
        one.old = got.old;
        one.term.write(data, () => { one.old = false; shown(); });
      })).catch(say);
    }
  }

  /** Listen as long as the panel is in sight. */
  async function listen() {
    if (stream || !inSight()) return;
    const own = (stream = new AbortController());
    try {
      do { // an answer has an end when much was printed (terminals.AT_ONCE): the next is asked for when this one is on the screen
        more = false;
        await requestStream(`${AT}/stream`, { body: { at: place }, signal: own.signal, onLine: hear });
      } while (more && !own.signal.aborted);
    } catch (err) {
      if (err.status === 403) [why, own.over] = [err.message, true];
    }
    if (stream === own) stream = null;
    tabs();
    if (!own.signal.aborted && !own.over) setTimeout(listen, 1000); // KVDeck was started anew, or the net was gone: nothing tells when it is back
  }
  function rest() {
    stream?.abort();
    stream = null;
  }

  async function begin() {
    const one = mine.get(active);
    try {
      const { id } = await post("open", { cols: one?.term?.cols || 80, rows: one?.term?.rows || 24 });
      await show(id, true);
    } catch (err) {
      say(err);
    }
  }
  async function end(id) {
    const t = list.find((x) => x.id === id);
    if (t?.runs && !(await ask(`${t.name} still runs “${t.runs}”. End it?`, [["End it", true], ["Cancel", null]]))) return;
    post("close", { id }).catch(say);
  }

  function toggle(on = !open) {
    open = on;
    panel()?.classList.toggle("is-hidden", !on);
    $("btn-workspace-terminal")?.setAttribute("aria-pressed", String(on));
    if (!on) return rest();
    news();
    wanted = active !== "output";
    if (active && active !== "output") show(active, true);
    else if (!active) tabs();
    if (stream) return;
    listen();
  }

  function resizer() {
    const bar = $("terminal-resizer");
    const set = (px) => {
      const high = Math.max(90, Math.min(px, (panel().parentElement.clientHeight || 600) - 120)); // some lines of both stay
      panel().style.height = `${high}px`;
      try { store?.setItem(HIGH, String(Math.round(high))); } catch { /* then the next page begins with the usual height */ }
    };
    const kept = Number(store?.getItem?.(HIGH));
    if (kept) panel().style.height = `${kept}px`;
    bar?.addEventListener("pointerdown", (ev) => {
      const [from, high] = [ev.clientY, panel().offsetHeight];
      bar.setPointerCapture(ev.pointerId);
      const move = (e) => set(high + from - e.clientY);
      bar.addEventListener("pointermove", move);
      bar.addEventListener("pointerup", () => bar.removeEventListener("pointermove", move), { once: true });
    });
    bar?.addEventListener("keydown", (ev) => {
      const by = { ArrowUp: 24, ArrowDown: -24 }[ev.key];
      if (by) { ev.preventDefault(); set(panel().offsetHeight + by); }
    });
    if (globalThis.ResizeObserver && $("terminal-body")) new ResizeObserver(measure).observe($("terminal-body"));
  }

  function recolour() {
    const css = getComputedStyle(document.documentElement);
    for (const m of mine.values()) m.term.options.theme = terminalColours((n) => css.getPropertyValue(n).trim());
  }
  /** An agent has opened a terminal. The page does not move under the person's hands: the button says so. */
  function news({ name, by } = {}) {
    const button = $("btn-workspace-terminal");
    if (!button || by && open) return;
    button.classList.toggle("has-news", Boolean(by));
    button.title = by ? `${by} works in ${name} (Ctrl+\`)` : "Terminals, and the output of agents' commands (Ctrl+`)";
  }

  function wire() {
    if (!panel()) return;
    resizer();
    $("btn-terminal-new").addEventListener("click", begin);
    $("btn-terminal-close").addEventListener("click", () => toggle(false));
    $("btn-workspace-terminal")?.addEventListener("click", () => toggle());
    $("terminal-tabs").addEventListener("click", (ev) => {
      const shut = ev.target.closest("[data-term-close]")?.dataset.termClose;
      const id = ev.target.closest("[data-term]")?.dataset.term;
      if (shut) end(shut);
      else if (id) show(id, true);
    });
    $("terminal-tabs").addEventListener("keydown", (ev) => {
      const ids = [...list.map((t) => t.id), "output"];
      const step = { ArrowRight: 1, ArrowLeft: -1 }[ev.key];
      const id = ev.target.closest("[data-term]")?.dataset.term;
      if (step && id) show(ids[(ids.indexOf(id) + step + ids.length) % ids.length]).then(() => $("terminal-tabs").querySelector(".is-active")?.focus());
      else if (ev.key === "Delete" && id !== "output") end(id);
      else if (ev.key === "Enter" && id) show(id, true);
    });
    const keys = $("terminal-keys");
    keys.innerHTML = KEYS.map(([name], i) => `<button type="button" class="btn btn-ghost btn-xs" data-key="${i}">${name}</button>`).join("");
    keys.addEventListener("mousedown", (ev) => ev.preventDefault()); // the keyboard stays open
    keys.addEventListener("click", (ev) => {
      const i = ev.target.closest("[data-key]")?.dataset.key;
      if (i) mine.get(active)?.type?.(KEYS[i][1]);
    });
    new MutationObserver(recolour).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    document.addEventListener("visibilitychange", () => (inSight() ? listen() : rest()));
  }

  return {
    wire, toggle, news,
    isOpen: () => open,
    /** The code view came into sight, or went. */
    sync: () => (inSight() ? listen() : rest()),
  };
}

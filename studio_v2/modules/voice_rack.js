/** The sliders for a character's voice, and the piece that runs the voice through them while he talks. */
import { CHARACTER_CONTROLS, CHARACTER_PRESETS, NATURAL, VoiceCharacter, cleanCharacter, defaultCharacter, isNatural } from "./voice_character.js";

const KEY = "kvdeck.voiceCharacter";
const read = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
const write = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private window */ } };
const PIECE = 1440; // 60 ms, so a slider is heard almost at once
const ACTS = { chirp: "hop", squeak: "hop", crack: "flap", rasp: "shiver" };

/** Sits between the sound that arrives and the speaker. `onAct(trick, kind)` fires when a squawk is heard, not when it is made. */
export function createVoicePerformer({ onAct = () => {}, wait = setTimeout, cancel = clearTimeout } = {}) {
  let engine = new VoiceCharacter(), settings = { ...NATURAL }, epoch = null, rate = 24000;
  let raw = [], kept = null, events = [], heard = 0;
  const timers = new Set();

  function begin(newRate, seed) {
    if (newRate !== rate) { rate = newRate; engine = new VoiceCharacter({ rate }); }
    engine.set(settings); engine.reset(seed); events = []; heard = 0;
  }
  const collect = () => { events.push(...engine.takeEvents()); };

  return {
    setSettings(p) { settings = cleanCharacter(p); engine.set(settings); },
    process(pcm, { sampleRate, epoch: ep }) {
      if (ep !== epoch || sampleRate !== rate) { epoch = ep; raw = []; begin(sampleRate, 1 + (Number(ep) || 0)); }
      raw.push(pcm);
      kept = { pieces: raw, sampleRate, seed: 1 + (Number(ep) || 0) };
      const out = engine.process(pcm); collect();
      return out;
    },
    finish() { const samples = engine.flush(); collect(); const ep = epoch; epoch = null; return { samples, sampleRate: rate, epoch: ep ?? undefined }; },
    stop() { for (const t of timers) cancel(t); timers.clear(); engine.reset(); events = []; heard = 0; epoch = null; },
    last: () => kept,
    /** True while a reply is still arriving. */
    busy: () => epoch !== null,
    poke() { engine.poke(); },
    /** The line again, made piece by piece as it is asked for, so a slider moved halfway is heard from there on. */
    *perform(last) {
      begin(last.sampleRate, last.seed); epoch = null;
      const x = new Float32Array(last.pieces.reduce((n, p) => n + p.length, 0));
      let k = 0;
      for (const p of last.pieces) { x.set(p, k); k += p.length; }
      for (let i = 0; i < x.length; i += PIECE) { const y = engine.process(x.slice(i, i + PIECE)); collect(); yield y; }
      const y = engine.flush(); collect(); yield y;
    },
    scheduled({ inMs, samples, sampleRate }) {
      while (events.length && events[0].at < heard + samples) {
        const e = events.shift(), t = wait(() => { timers.delete(t); onAct(ACTS[e.type], e.type); }, inMs + ((e.at - heard) * 1000) / sampleRate);
        timers.add(t);
      }
      heard += samples;
    },
  };
}

export function createVoiceRack({ panel, performer, replay }) {
  let bird = "penguin", settings = { ...NATURAL }, on = true, open = false, note = null;
  const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
  const IDLE = "Move a slider and he says his last line while you listen.";
  /** Play, or say why not. */
  function hear() { if (!replay() && note) note.textContent = performer.busy() ? "He is still talking. You will hear it now." : "He has not said anything yet. Start talking to him first."; }
  const saved = () => read(`${KEY}.saved`, {});
  const apply = () => performer.setSettings(on ? settings : NATURAL);
  const slot = (id) => `${KEY}.v2.${id}`;
  const keep = () => { write(slot(bird), settings); apply(); };
  /** Settings from before the characters had their own default: kept as a named voice, no longer the start. */
  function moveOld(id) {
    const old = read(`${KEY}.${id}`, null);
    if (!old) return;
    if (!isNatural(cleanCharacter(old))) write(`${KEY}.saved`, { ...saved(), [`Earlier mix (${id})`]: cleanCharacter(old) });
    try { localStorage.removeItem(`${KEY}.${id}`); } catch { /* private window */ }
  }

  function change(next, { play = true } = {}) { settings = cleanCharacter(next); on = true; keep(); paint(); if (play) hear(); }

  function paint() {
    if (!panel) return;
    panel.classList.toggle("is-hidden", !open);
    if (!open) { panel.replaceChildren(); return; }
    const mine = saved(), all = { ...CHARACTER_PRESETS, ...mine };
    const match = Object.keys(all).find((n) => CHARACTER_CONTROLS.every(({ id }) => Math.abs((all[n][id] || 0) - settings[id]) < 1e-6));
    const pick = el("select", { ariaLabel: "Voice preset" }, ...(match ? [] : [el("option", { value: "", textContent: "Custom", selected: true })]),
      ...Object.keys(all).map((n) => el("option", { value: n, textContent: n, selected: n === match })));
    pick.addEventListener("change", () => all[pick.value] && change(all[pick.value]));
    const rows = CHARACTER_CONTROLS.map(({ id, label, min, max, step, hint }) => {
      const value = el("output", { textContent: String(settings[id]) });
      const slider = el("input", { type: "range", min, max, step, value: settings[id], ariaLabel: `${label}. ${hint}` });
      slider.value = settings[id]; slider.dataset.slider = id;
      slider.addEventListener("input", () => { settings = cleanCharacter({ ...settings, [id]: slider.valueAsNumber }); value.textContent = String(settings[id]); on = true; keep(); hear(); if (id === "squawk" && settings.squawk) performer.poke(); });
      slider.addEventListener("change", () => { paint(); panel.querySelector(`[data-slider=${id}]`)?.focus({ preventScroll: true }); hear(); });
      return el("label", { className: "rack-row", title: hint }, el("span", { textContent: label }), slider, value);
    });
    const button = (text, click, pressed) => { const b = el("button", { type: "button", className: "avatar-chip", textContent: text }); if (pressed !== undefined) b.setAttribute("aria-pressed", String(pressed)); b.addEventListener("click", click); return b; };
    const save = button("Save as…", () => {
      const name = window.prompt("Name this voice")?.trim().slice(0, 40);
      if (!name || CHARACTER_PRESETS[name]) return;
      write(`${KEY}.saved`, { ...saved(), [name]: settings }); paint();
    });
    const extra = mine[match] ? [button("Delete", () => { const s = saved(); delete s[match]; write(`${KEY}.saved`, s); paint(); })] : [];
    note = el("p", { className: "rack-note", textContent: IDLE });
    panel.replaceChildren(
      el("div", { className: "rack-head" }, el("strong", { textContent: "Voice character" }), button(on ? "Effects on" : "Effects off", () => { on = !on; apply(); paint(); hear(); }, on)),
      pick, ...rows, el("div", { className: "rack-foot" }, button("Replay last line", hear), save, ...extra),
      note,
    );
  }

  return {
    setBird(id) { bird = id; moveOld(id); settings = cleanCharacter(read(slot(id), defaultCharacter(id))); on = true; apply(); paint(); },
    toggle() { open = !open; paint(); return open; },
    isOpen: () => open,
    /** A squawk is being heard now. */
    flash(kind) {
      const row = panel?.querySelector("[data-slider=squawk]")?.closest(".rack-row");
      if (!row) return;
      row.classList.remove("is-heard"); void row.offsetWidth; row.classList.add("is-heard");
      if (note) note.textContent = `${kind[0].toUpperCase()}${kind.slice(1)}!`;
    },
    isPlain: () => !on || isNatural(settings),
  };
}

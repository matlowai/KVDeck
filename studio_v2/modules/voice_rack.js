/** The sliders for a character's voice, and the piece that runs the voice through them while he talks. */
import { CHARACTER_CONTROLS, CHARACTER_PRESETS, NATURAL, VoiceCharacter, cleanCharacter, isNatural } from "./voice_character.js";

const KEY = "kvdeck.voiceCharacter";
const read = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
const write = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private window */ } };
const PIECE = 3840;
const ACTS = { chirp: "hop", squeak: "hop", crack: "flap", rasp: "shiver" };

/** Sits between the sound that arrives and the speaker. `onAct` fires when a squawk is heard, not when it is made. */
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
    perform(last) {
      begin(last.sampleRate, last.seed); epoch = null;
      const x = new Float32Array(last.pieces.reduce((n, p) => n + p.length, 0)), out = [];
      let k = 0;
      for (const p of last.pieces) { x.set(p, k); k += p.length; }
      for (let i = 0; i < x.length; i += PIECE) { out.push(engine.process(x.slice(i, i + PIECE))); collect(); }
      out.push(engine.flush()); collect();
      return out;
    },
    scheduled({ inMs, samples, sampleRate }) {
      while (events.length && events[0].at < heard + samples) {
        const e = events.shift(), t = wait(() => { timers.delete(t); onAct(ACTS[e.type]); }, inMs + ((e.at - heard) * 1000) / sampleRate);
        timers.add(t);
      }
      heard += samples;
    },
  };
}

export function createVoiceRack({ panel, performer, replay }) {
  let bird = "penguin", settings = { ...NATURAL }, on = true, open = false;
  const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
  const saved = () => read(`${KEY}.saved`, {});
  const apply = () => performer.setSettings(on ? settings : NATURAL);
  const keep = () => { write(`${KEY}.${bird}`, settings); apply(); };

  function change(next, { play = true } = {}) { settings = cleanCharacter(next); on = true; keep(); paint(); if (play) replay(); }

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
      slider.value = settings[id];
      slider.addEventListener("input", () => { settings = cleanCharacter({ ...settings, [id]: slider.valueAsNumber }); value.textContent = String(settings[id]); on = true; keep(); });
      slider.addEventListener("change", () => { paint(); replay(); });
      return el("label", { className: "rack-row", title: hint }, el("span", { textContent: label }), slider, value);
    });
    const button = (text, click, pressed) => { const b = el("button", { type: "button", className: "avatar-chip", textContent: text }); if (pressed !== undefined) b.setAttribute("aria-pressed", String(pressed)); b.addEventListener("click", click); return b; };
    const save = button("Save as…", () => {
      const name = window.prompt("Name this voice")?.trim().slice(0, 40);
      if (!name || CHARACTER_PRESETS[name]) return;
      write(`${KEY}.saved`, { ...saved(), [name]: settings }); paint();
    });
    const extra = mine[match] ? [button("Delete", () => { const s = saved(); delete s[match]; write(`${KEY}.saved`, s); paint(); })] : [];
    panel.replaceChildren(
      el("div", { className: "rack-head" }, el("strong", { textContent: "Voice character" }), button(on ? "Effects on" : "Effects off", () => { on = !on; apply(); paint(); replay(); }, on)),
      pick, ...rows, el("div", { className: "rack-foot" }, button("Replay last line", replay), save, ...extra),
      el("p", { className: "rack-note", textContent: "Let go of a slider to hear his last line again." }),
    );
  }

  return {
    setBird(id) { bird = id; settings = cleanCharacter(read(`${KEY}.${id}`, NATURAL)); on = true; apply(); paint(); },
    toggle() { open = !open; paint(); return open; },
    isOpen: () => open,
    isPlain: () => !on || isNatural(settings),
  };
}

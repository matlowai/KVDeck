/**
 * Turns a clean synthetic voice into a character, piece by piece, as the sound arrives.
 *
 * Voiced speech is cut into single beats of the vocal cords (two periods, windowed) and laid down again.
 * How far apart the beats land sets the pitch, how fast each is read sets the size of the body, and how
 * quickly we walk through the original sets the pace. Everything odd (cracks, chirps, rasp) is done by moving
 * those same beats, so it is still his own voice. No Web Audio in here, so it can be tested without a browser.
 */
export const CHARACTER_CONTROLS = [
  { id: "pitch", label: "Pitch", min: -6, max: 8, step: 0.5, hint: "Semitones up or down" },
  { id: "size", label: "Size", min: -1, max: 1, step: 0.05, hint: "Body size, apart from pitch: big on the left, tiny on the right" },
  { id: "pacing", label: "Pacing", min: 0, max: 1, step: 0.05, hint: "Uneven rhythm: lingers on endings, varies pauses" },
  { id: "life", label: "Life", min: 0, max: 1, step: 0.05, hint: "Pitch wobble, breath and small irregularities" },
  { id: "squawk", label: "Squawk", min: 0, max: 1, step: 0.05, hint: "Voice cracks, chirps and rasp on starts, excited words and endings" },
  { id: "beak", label: "Beak", min: 0, max: 1, step: 0.05, hint: "Hollow, nasal ring of a beak" },
];

export const NATURAL = Object.freeze({ pitch: 0, size: 0, pacing: 0, life: 0, squawk: 0, beak: 0 });

export const CHARACTER_PRESETS = {
  Natural: NATURAL,
  "Little penguin": { pitch: 4, size: 0.45, pacing: 0.45, life: 0.35, squawk: 0.35, beak: 0.35 },
  "Old archmage": { pitch: -2.5, size: -0.35, pacing: 0.7, life: 0.55, squawk: 0.1, beak: 0.2 },
  Feral: { pitch: 3, size: 0.3, pacing: 1, life: 0.8, squawk: 1, beak: 0.55 },
};

/** How each character sounds until someone changes it. The plain orb keeps the plain voice. */
export const CHARACTER_DEFAULTS = { penguin: "Little penguin", archmage: "Old archmage" };
export const defaultCharacter = (who) => CHARACTER_PRESETS[CHARACTER_DEFAULTS[who]] || NATURAL;

export function cleanCharacter(p = {}) {
  return Object.fromEntries(CHARACTER_CONTROLS.map(({ id, min, max }) => {
    const v = Number(p?.[id]);
    return [id, Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : 0];
  }));
}

export const isNatural = (p) => CHARACTER_CONTROLS.every(({ id }) => !p?.[id]);

const HOP = 240; // one measurement every 10 ms
const DEC = 4; // pitch is searched on a 6 kHz copy, then refined
const WIN = 180; // 30 ms of that copy
const LAG_MIN = 11;
const LAG_MAX = 88; // 68 Hz
const REST = 144; // step through sounds without pitch: 6 ms

function randomFrom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Samples addressed by their place in the whole reply; the used-up front is thrown away now and then. */
class Tape {
  constructor() { this.a = new Float32Array(48000); this.base = 0; this.end = 0; }
  room(end) {
    if (end - this.base <= this.a.length) return;
    const b = new Float32Array(Math.max(this.a.length * 2, end - this.base + 24000));
    b.set(this.a); this.a = b;
  }
  push(x) { this.room(this.end + x.length); this.a.set(x, this.end - this.base); this.end += x.length; }
  at(i) { const k = i - this.base; return k >= 0 && k < this.a.length ? this.a[k] : 0; }
  add(i, v) { if (i >= this.base) { this.room(i + 1); this.a[i - this.base] += v; } }
  forget(upTo) {
    const n = Math.floor(upTo) - this.base;
    if (n < 24000) return;
    this.a.copyWithin(0, n); this.a.fill(0, this.a.length - n); this.base += n;
  }
}

function peakFilter(rate, hz, q, db) {
  const A = 10 ** (db / 40), w = (2 * Math.PI * hz) / rate, al = Math.sin(w) / (2 * q), c = Math.cos(w), a0 = 1 + al / A;
  const k = [(1 + al * A) / a0, (-2 * c) / a0, (1 - al * A) / a0, (-2 * c) / a0, (1 - al / A) / a0];
  let z1 = 0, z2 = 0;
  return (x) => { const y = k[0] * x + z1; z1 = k[1] * x - k[3] * y + z2; z2 = k[2] * x - k[4] * y; return y; };
}

export class VoiceCharacter {
  constructor({ rate = 24000 } = {}) {
    this.rate = rate;
    this.p = { ...NATURAL };
    this.reset();
  }

  set(params) { this.p = cleanCharacter(params); }

  /** Start a new reply. The same seed and settings give the same performance again. */
  reset(seed = 1) {
    this.rnd = randomFrom(seed); this.breath = randomFrom(seed + 1); // two, so slicing the sound differently changes nothing
    this.x = new Tape(); this.d = new Tape(); this.y = new Tape(); this.level = new Tape(); this.inLoud = 0; this.outLoud = 0; this.makeup = 1;
    this.frames = []; this.marks = []; this.iMark = 0;
    this.ta = 0; this.ts = 0; this.sent = 0; this.beat = 0; this.done = false;
    this.peak = 0.03; this.quiet = true; this.quietFor = 1; this.talkFor = 0; this.phrasePeak = 0.03; this.usualHz = 0;
    this.speed = 1; this.pause = 1; this.act = null; this.acted = false; this.rest = 0; this.wander = [this.rnd() * 6.3, this.rnd() * 6.3, this.rnd() * 6.3];
    this.hold = null; this.lastVoiced = null; this.env = 0; this.hp = 0; this.noiseLast = 0; this.beak = null; this.beakFor = -1;
    this.working = false; this.events = []; this.seed = seed; this.chances = 0; this.poked = false;
  }

  /** Squawk now, even in a pause once he has said something. For someone who is moving the slider. */
  poke() { this.poked = true; }

  /** Luck that belongs to a place in the sound. Turning Squawk up adds squawks and keeps the ones there were. */
  #luck(n) { return randomFrom(this.seed * 7919 + this.iMark * 31 + n)(); }

  /** Starts and endings of phrases. One of the first two always squawks, so even a short line shows the slider. */
  #edge(odds) {
    const { squawk } = this.p;
    this.chances += 1;
    if (!squawk) return false;
    return this.#luck(1) < odds * squawk || (this.chances === 2 && !this.acted) || (this.chances === 1 && this.#luck(2) < 0.5);
  }

  process(input) {
    if (isNatural(this.p)) {
      if (!this.working) return input;
      const tail = this.flush(); // switched off in the middle of a reply
      const out = new Float32Array(tail.length + input.length);
      out.set(tail); out.set(input, tail.length);
      return out;
    }
    this.working = true;
    this.x.push(input); this.#decimate(); this.#measure(false); this.#mark(false); this.#speak(false);
    return this.#take(this.ts - 700);
  }

  /** The last bit of the reply. */
  flush() {
    if (!this.working) return new Float32Array(0);
    this.done = true;
    this.#measure(true); this.#mark(true); this.#speak(true);
    const out = this.#take(this.ts + 500), events = this.events;
    this.reset(Math.floor(this.rnd() * 1e9)); this.events = events;
    return out;
  }

  /** What he did since last asked: [{ type, at }], `at` in output samples since the reply began. */
  takeEvents() { const e = this.events; this.events = []; return e; }

  #decimate() {
    const { x, d } = this, n = Math.floor(x.end / DEC) - d.end;
    if (n <= 0) return;
    const o = new Float32Array(n);
    for (let i = 0; i < n; i += 1) { const k = (d.end + i) * DEC; o[i] = (x.at(k) + x.at(k + 1) + x.at(k + 2) + x.at(k + 3)) / 4; }
    d.push(o);
  }

  #measure(last) {
    const { d } = this;
    for (;;) {
      const c = Math.round((this.frames.length * HOP) / DEC), a = c - WIN / 2;
      if (last ? c >= d.end : a + WIN + LAG_MAX > d.end) return;
      let e0 = 1e-9;
      for (let i = 0; i < WIN; i += 1) { const v = d.at(a + i); e0 += v * v; }
      const rms = Math.sqrt(e0 / WIN), r = new Float32Array(LAG_MAX + 2);
      let best = 0;
      if (rms > 0.004) {
        for (let L = LAG_MIN - 1; L <= LAG_MAX + 1; L += 1) {
          let s = 0, e = 1e-9;
          for (let i = 0; i < WIN; i += 1) { const v = d.at(a + i + L); s += d.at(a + i) * v; e += v * v; }
          r[L] = s / Math.sqrt(e0 * e);
          if (L >= LAG_MIN && L <= LAG_MAX && r[L] > best) best = r[L];
        }
      }
      let period = 0;
      if (best > 0.55) {
        for (let L = LAG_MIN; L <= LAG_MAX; L += 1) { // the first strong peak, so we do not land an octave low
          if (r[L] >= 0.88 * best && r[L] >= r[L - 1] && r[L] >= r[L + 1]) {
            const q = r[L - 1] - 2 * r[L] + r[L + 1];
            period = DEC * (L + (q < 0 ? (0.5 * (r[L - 1] - r[L + 1])) / q : 0));
            break;
          }
        }
      }
      this.frames.push({ rms, period });
    }
  }

  #frame(t) { return this.frames[Math.min(this.frames.length - 1, Math.max(0, Math.round(t / HOP)))]; }

  #mark(last) {
    const { x, marks } = this;
    for (;;) {
      const m = marks[marks.length - 1], t = m ? m.t + m.period : 0;
      if (last ? t >= x.end : t + 900 > x.end || t / HOP + 1 > this.frames.length) return;
      const f = this.#frame(t);
      if (!f) return;
      if (!f.period) { marks.push({ t: Math.round(t), period: REST, voiced: false, rms: f.rms }); continue; }
      const P = Math.round(f.period);
      let bestT = Math.round(t), best = -Infinity;
      const R = m?.voiced ? Math.max(2, Math.round(P * 0.15)) : Math.round(P / 2);
      for (let k = -R; k <= R; k += 1) {
        const c = Math.round(t) + k;
        if (m && c <= m.t + P * 0.5) continue;
        let s;
        if (m?.voiced) { s = 0; for (let i = -(P >> 1); i < P >> 1; i += 2) s += x.at(c + i) * x.at(m.t + i); } else s = Math.abs(x.at(c));
        if (s > best) { best = s; bestT = c; }
      }
      marks.push({ t: bestT, period: P, voiced: true, rms: f.rms });
    }
  }

  #start(type, seconds) {
    seconds *= 0.7 + 0.8 * this.p.squawk; this.acted = true;
    this.act = { type, from: this.ts, len: seconds * this.rate };
    this.rest = this.ts + this.rate * (seconds + 1.4 - 1.1 * this.p.squawk);
    this.events.push({ type, at: Math.round(this.ts) });
  }

  #speak(last) {
    const { p, marks, rnd, rate } = this;
    while (marks.length) {
      while (this.iMark + 1 < marks.length && Math.abs(marks[this.iMark + 1].t - this.ta) <= Math.abs(marks[this.iMark].t - this.ta)) this.iMark += 1;
      if (!this.hold && (last ? this.ta >= this.x.end : this.iMark + 1 >= marks.length)) return;
      // A held sound ends here, before a beat is chosen: a step measured from the held one would skip real speech.
      if (this.hold && this.ts >= this.hold.until) { this.hold = null; this.act = null; continue; }
      const m = this.hold?.mark || marks[this.iMark], sec = m.period / rate;

      if (this.poked && !this.act && !this.hold && this.lastVoiced && !(m.voiced && m.rms > 0.07 * this.peak)) {
        this.poked = false; this.#start("squeak", 0.1);
        this.hold = { mark: this.lastVoiced, until: this.ts + this.act.len };
        continue;
      }
      // Where are we in the phrase?
      this.peak = Math.max(this.peak * 0.9995, m.rms);
      const silent = m.rms < Math.max(0.004, 0.07 * this.peak), free = this.ts >= this.rest && !this.hold;
      let ending = false;
      if (silent) {
        if (!this.quiet && this.quietFor > 0.04) {
          this.quiet = true; this.pause = 1 + p.pacing * (rnd() * 1.3 - 0.35);
          if (free && this.talkFor > 0.35 && this.lastVoiced && this.#edge(0.8)) {
            this.#start("squeak", 0.08 + 0.07 * this.#luck(3));
            this.hold = { mark: this.lastVoiced, until: this.ts + this.act.len };
            continue;
          }
          this.talkFor = 0;
        }
        this.quietFor += sec;
      } else {
        if (this.quiet && m.voiced) {
          this.quiet = false; this.phrasePeak = m.rms;
          if (free && this.quietFor > 0.12 && this.#edge(0.7)) this.#start(this.#luck(4) < 0.6 ? "chirp" : "crack", 0.07 + 0.06 * this.#luck(5));
        }
        this.quietFor = 0; this.talkFor += sec; this.phrasePeak = Math.max(this.phrasePeak * 0.999, m.rms);
        ending = m.voiced && this.talkFor > 0.4 && m.rms < 0.45 * this.phrasePeak;
      }
      if (m.voiced && !silent) {
        const hz = rate / m.period;
        this.usualHz = this.usualHz ? this.usualHz + 0.01 * (hz - this.usualHz) : hz;
        if (this.poked && !this.act && !this.hold) {
          this.poked = false; this.#start(rnd() < 0.5 ? "chirp" : "crack", 0.1);
        } else if (this.ts >= this.rest && !this.hold) {
          if (hz > 1.22 * this.usualHz && m.rms > 0.5 * this.phrasePeak && this.#luck(6) < 0.08 * p.squawk) this.#start(this.#luck(7) < 0.5 ? "crack" : "chirp", 0.06 + 0.08 * this.#luck(8));
          else if (ending && this.#luck(9) < 0.08 * p.squawk) this.#start(this.#luck(10) < 0.6 ? "rasp" : "crack", 0.1 + 0.1 * this.#luck(11));
        }
        if (!this.hold) this.lastVoiced = m;
      }

      // Pace
      const T = this.ts / rate, w = this.wander;
      let want = 1 + 0.11 * p.pacing * (Math.sin(1.7 * T + w[0]) + 0.7 * Math.sin(4.1 * T + w[1]));
      if (silent) want /= this.pause; else if (ending) want *= 1 - 0.32 * p.pacing;
      this.speed += (want - this.speed) * Math.min(1, sec / 0.03);

      // Pitch, body, roughness
      let lift = 1, body = 1, rough = 0.12 * p.life, loud = 1;
      if (this.act) {
        const u = (this.ts - this.act.from) / this.act.len, edge = Math.max(0, Math.min(1, u * 6, (1 - u) * 6));
        if (u >= 1) { this.act = null; this.hold = null; } else {
          const k = 0.3 + 0.8 * p.squawk;
          if (this.act.type === "crack") { lift = 1 + 0.75 * k * edge; body = 1 + 0.08 * edge; }
          if (this.act.type === "chirp") { lift = 1 + 1.0 * k * Math.sin(Math.PI * u); body = 1 + 0.12 * edge; }
          if (this.act.type === "rasp") rough = Math.max(rough, 0.8 * k * edge);
          if (this.act.type === "squeak") { lift = 1.15 + 1.1 * k * u; body = 1.15; loud = 0.8 * (1 - u) ** 0.7; }
        }
      }
      this.beat += 1;
      const wob = p.life * (0.022 * Math.sin(2.9 * T + w[2]) + 0.012 * Math.sin(34 * T) + 0.012 * (rnd() * 2 - 1)) + 0.05 * rough * (rnd() * 2 - 1);
      const pitch = m.voiced ? 2 ** (p.pitch / 12) * lift * (1 + wob) : 1, read = 2 ** (0.42 * p.size) * body;
      // Use the real distance to the next beat, so with everything at rest each beat lands exactly where it was.
      const gap = this.hold ? m.period : (marks[this.iMark + 1]?.t ?? m.t + m.period) - m.t;
      const step = Math.max(24, gap / pitch), half = Math.min(640, m.period / read);
      let g = loud * Math.sqrt(Math.min(2, step / half));
      if (m.voiced) g *= 1 - rough * (this.beat % 2 ? 0.65 : 0) - 0.08 * p.life * rnd();
      // Repeating the same scrap of noise rings, so pick a slightly different spot each time.
      const from = m.voiced ? m.t : m.t + (this.speed === 1 ? 0 : (rnd() - 0.5) * REST * Math.min(1, 6 * Math.abs(1 - this.speed)));
      const lo = Math.ceil(this.ts - half), hi = Math.floor(this.ts + half);
      for (let i = Math.max(lo, this.sent); i <= hi; i += 1) {
        const o = i - this.ts, s = from + o * read, k = Math.floor(s), fr = s - k;
        this.y.add(i, g * (0.5 + 0.5 * Math.cos((Math.PI * o) / half)) * (this.x.at(k) * (1 - fr) + this.x.at(k + 1) * fr));
      }
      for (let i = Math.ceil(this.ts); i < this.ts + step; i += 1) this.level.add(i, silent ? 0 : m.rms * loud);
      this.ts += step;
      if (!this.hold) this.ta += step * this.speed;
    }
  }

  #take(upTo) {
    const end = Math.max(this.sent, Math.floor(upTo)), n = end - this.sent, out = new Float32Array(n), { p, rate } = this;
    if (this.beakFor !== p.beak) {
      this.beakFor = p.beak;
      this.beak = p.beak ? [peakFilter(rate, 280, 0.7, -9 * p.beak), peakFilter(rate, 1750, 2.6, 9 * p.beak), peakFilter(rate, 3300, 3.5, 7 * p.beak), peakFilter(rate, 900, 1.2, -5 * p.beak)] : [];
    }
    for (let i = 0; i < n; i += 1) {
      let v = this.y.at(this.sent + i);
      this.env += (Math.abs(v) - this.env) * (Math.abs(v) > this.env ? 0.02 : 0.002);
      if (p.life) { const z = this.breath() * 2 - 1; this.hp = 0.6 * (this.hp + z - this.noiseLast); this.noiseLast = z; v += 0.09 * p.life * this.env * this.hp; }
      for (const f of this.beak) v = f(v);
      const want = this.level.at(this.sent + i);
      if (want) { // stay as loud as the voice that came in
        this.inLoud += (want * want - this.inLoud) * 0.00015; this.outLoud += (v * v - this.outLoud) * 0.00015;
        this.makeup += (Math.min(2.2, Math.max(0.6, Math.sqrt((this.inLoud + 1e-6) / (this.outLoud + 1e-6)))) - this.makeup) * 0.0004;
      }
      v *= this.makeup;
      const a = Math.abs(v);
      out[i] = a <= 0.7 ? v : Math.sign(v) * (0.7 + 0.28 * Math.tanh((a - 0.7) / 0.28));
    }
    this.sent = end;
    this.y.forget(this.sent - 1500); this.level.forget(this.sent - 1500); this.x.forget(this.ta - 4000); this.d.forget((this.ta - 4000) / DEC);
    return out;
  }
}

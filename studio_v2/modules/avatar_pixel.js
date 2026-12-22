// Archmage penguin, pixel avatar. Everything is rasterised in code on a 160x160
// buffer (indexed palette -> ImageData) and scaled up with image-rendering: pixelated.
//
//   const a = mountPixelPenguin(host);
//   a.setState('check'|'listening'|'thinking'|'speaking'|'muted');
//   a.setLevel(0..1)  its own voice    a.setMic(0..1)  the user's voice
//   a.destroy()

const W = 160, H = 160;
const TAU = Math.PI * 2;

// ---------------------------------------------------------------- palette
const HEX = [
  null,
  '#060818', // 1 ink
  '#0b0f2b', // 2 navy0
  '#121a46', // 3 navy1
  '#1d2b69', // 4 navy2
  '#2f4a9c', // 5 navy3
  '#5c8ee6', // 6 rim
  '#b4d2fb', // 7 pale
  '#35486f', // 8 belly0
  '#55709c', // 9 belly1
  '#7f9abf', // 10 belly2
  '#b7cde6', // 11 belly3
  '#163f95', // 12 throat0
  '#2b74d4', // 13 throat1
  '#86d2ff', // 14 throat2
  '#474f70', // 15 silver0
  '#98a4c6', // 16 silver1
  '#eef4ff', // 17 silver2
  '#08227e', // 18 eye0
  '#1d5cff', // 19 eye1
  '#55c6ff', // 20 eye2
  '#ffffff', // 21 white
  '#262c4e', // 22 beak
  '#c0431c', // 23 orange0
  '#ff7a1c', // 24 orange1
  '#ffb438', // 25 orange2
  '#ffeb9c', // 26 yellow
  '#4c1230', // 27 ember red 0
  '#99282f', // 28 ember red 1
  '#221f36', // 29 foot0
  '#4d4a70', // 30 foot1
  '#b9bcdd', // 31 claw
  '#3d0d1e', // 32 mouth
];
const INK = 1, N0 = 2, N1 = 3, N2 = 4, N3 = 5, RIM = 6, PALE = 7, B0 = 8, B1 = 9, B2 = 10, B3 = 11,
  T0 = 12, T1 = 13, T2 = 14, S0 = 15, S1 = 16, S2 = 17, E0 = 18, E1 = 19, E2 = 20, WHITE = 21,
  BEAK = 22, O0 = 23, O1 = 24, O2 = 25, YEL = 26, R0 = 27, R1 = 28, F0 = 29, F1 = 30, CLAW = 31, MOUTH = 32;

const LE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
const PAL = new Uint32Array(HEX.map((h) => {
  if (!h) return 0;
  const r = parseInt(h.slice(1, 3), 16), g = parseInt(h.slice(3, 5), 16), b = parseInt(h.slice(5, 7), 16);
  return (LE ? (255 << 24) | (b << 16) | (g << 8) | r : (r << 24) | (g << 16) | (b << 8) | 255) >>> 0;
}));

// ---------------------------------------------------------------- rasteriser
function createRaster() {
  const main = new Uint8Array(W * H);
  const layer = new Uint8Array(W * H);
  let x0 = W, y0 = H, x1 = -1, y1 = -1; // layer bounds
  let clipMode = false;                  // paint only where the layer already has pixels
  const xs = new Float64Array(64);

  function set(x, y, c) {
    if (x < 0 || y < 0 || x >= W || y >= H) return;
    const i = y * W + x;
    if (clipMode) { if (layer[i]) layer[i] = c; return; }
    layer[i] = c;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  // Scanline fill of a flat [x,y,x,y...] polygon, sampled at pixel centres.
  function poly(p, c) {
    const n = p.length;
    let lo = Infinity, hi = -Infinity;
    for (let i = 1; i < n; i += 2) { if (p[i] < lo) lo = p[i]; if (p[i] > hi) hi = p[i]; }
    for (let y = Math.max(0, Math.floor(lo)); y <= Math.min(H - 1, Math.ceil(hi)); y++) {
      const sy = y + 0.5;
      let k = 0;
      for (let i = 0; i < n; i += 2) {
        const ax = p[i], ay = p[i + 1], bx = p[(i + 2) % n], by = p[(i + 3) % n];
        if ((ay <= sy && by > sy) || (by <= sy && ay > sy)) {
          const v = ax + (sy - ay) / (by - ay) * (bx - ax);
          let j = k++;
          while (j > 0 && xs[j - 1] > v) { xs[j] = xs[j - 1]; j--; }
          xs[j] = v;
        }
      }
      for (let i = 0; i + 1 < k; i += 2) {
        const e = Math.ceil(xs[i + 1] - 0.5);
        for (let x = Math.ceil(xs[i] - 0.5); x < e; x++) set(x, y, c);
      }
    }
  }
  function ellipse(cx, cy, rx, ry, c) {
    for (let y = Math.floor(cy - ry); y <= Math.ceil(cy + ry); y++) {
      const dy = (y + 0.5 - cy) / ry;
      if (dy * dy > 1) continue;
      const w = rx * Math.sqrt(1 - dy * dy);
      const e = Math.ceil(cx + w - 0.5);
      for (let x = Math.ceil(cx - w - 0.5); x < e; x++) set(x, y, c);
    }
  }
  function line(ax, ay, bx, by, c) {
    let x = Math.round(ax), y = Math.round(ay);
    const ex = Math.round(bx), ey = Math.round(by);
    const dx = Math.abs(ex - x), dy = -Math.abs(ey - y), sx = x < ex ? 1 : -1, sy = y < ey ? 1 : -1;
    let err = dx + dy;
    for (let guard = 0; guard < 400; guard++) {
      set(x, y, c);
      if (x === ex && y === ey) break;
      const e2 = 2 * err;
      if (e2 >= dy) { err += dy; x += sx; }
      if (e2 <= dx) { err += dx; y += sy; }
    }
  }
  // Commit the layer onto the picture, with an ink outline and a moonlit rim.
  function stamp(rim = 0, ink = INK) {
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const i = y * W + x;
        let c = layer[i];
        if (!c) continue;
        const up = y > 0 ? layer[i - W] : 0, rt = x < W - 1 ? layer[i + 1] : 0;
        const dn = y < H - 1 ? layer[i + W] : 0, lf = x > 0 ? layer[i - 1] : 0;
        if (rim && (!rt || (!up && lf && rt && x > 66))) c = rim;
        else if (ink && (!up || !rt || !dn || !lf)) c = ink;
        main[i] = c;
      }
    }
    for (let y = y0; y <= y1; y++) layer.fill(0, y * W + x0, y * W + x1 + 1);
    x0 = W; y0 = H; x1 = -1; y1 = -1;
  }
  return {
    main, set, poly, ellipse, line, stamp,
    clip(v) { clipMode = v; },
    clear() { main.fill(0); },
  };
}

// ---------------------------------------------------------------- small helpers
const clamp = (v, a = 0, b = 1) => (v < a ? a : v > b ? b : v);
const lerp = (a, b, t) => a + (b - a) * t;
const approach = (v, target, dt, tau) => v + (target - v) * (1 - Math.exp(-dt / tau));
const smooth = (t) => t * t * (3 - 2 * t);
const rand = (a, b) => a + Math.random() * (b - a);
// flat point list through a transform
function map(pts, f) {
  const out = new Array(pts.length);
  for (let i = 0; i < pts.length; i += 2) {
    const [x, y] = f(pts[i], pts[i + 1]);
    out[i] = x; out[i + 1] = y;
  }
  return out;
}
function rot(px, py, a) {
  const c = Math.cos(a), s = Math.sin(a);
  return (x, y) => [px + (x - px) * c - (y - py) * s, py + (x - px) * s + (y - py) * c];
}

// ---------------------------------------------------------------- poses per state
const POSE = {
  check:     { lean: 0,  hx: -1, hy: 3, tilt: 0.11,  eye: 0.42, glow: 0.35, lookX: 0, lookY: 1,  wing: 0.92, float: 0, breath: 0.20, sway: 0.7, embers: 1.6, perk: 0 },
  listening: { lean: 8,  hx: 2,  hy: 2, tilt: -0.17, eye: 1,    glow: 0.65, lookX: 1, lookY: 0,  wing: 0.55, float: 0, breath: 0.30, sway: 0.8, embers: 2.2, perk: 1 },
  thinking:  { lean: -2, hx: -2, hy: -2, tilt: -0.36, eye: 0.92, glow: 0.8, lookX: 0, lookY: -1, wing: 0.74, float: 1, breath: 0.34, sway: 1.5, embers: 9,   perk: 0 },
  speaking:  { lean: 1,  hx: 0,  hy: 0, tilt: -0.02, eye: 1,    glow: 0.7,  lookX: 0, lookY: 0,  wing: 0.46, float: 0, breath: 0.34, sway: 1.1, embers: 2.6, perk: 0.3 },
  muted:     { lean: -1, hx: -4, hy: 9, tilt: 0.36,  eye: 0.45, glow: 0,    lookX: 0, lookY: 1,  wing: 1.3,  float: 0, breath: 0.17, sway: 0.4, embers: 0.7, perk: 0 },
};

// ---------------------------------------------------------------- scene
function createPainter() {
  const R = createRaster();

  // Everything on the body breathes and leans; feet stay planted.
  let lean = 0, breath = 0, hop = 0;
  const body = (x, y) => {
    const h = clamp((146 - y) / 110);
    const chest = Math.max(0, 1 - Math.abs(y - 100) / 46);
    return [x + lean * h + (x - 84) * breath * 0.022 * chest, y - breath * 1.3 * h - hop];
  };

  function backCape(s) {
    const w = (i, k = 1) => Math.sin(s.clock * 1.5 + i * 1.3) * s.sway * k;
    const P = [
      ...map([62, 64, 104, 64, 115, 86], body),
      ...map([122 + w(0, 0.8), 112, 130 + w(1, 1.6), 132, 138 + w(2, 2.4), 147 + w(3, 0.6),
        126 + w(3), 143, 116 + w(4), 147, 102, 142, 86, 145, 70, 142, 56 + w(5), 147, 44 + w(6), 143,
        28 + w(7, 2.4), 148 + w(8, 0.6), 35 + w(8, 1.6), 132, 42 + w(9, 0.8), 112], (x, y) => [x + lean * 0.12, y - hop]),
      ...map([47, 88], body),
    ];
    R.poly(P, N1);
    R.clip(true);
    // folds: long dark and lighter creases falling from the shoulders
    const folds = [[54, 80, 37, 148, N0], [58, 82, 47, 146, N2], [61, 86, 54, 148, N0], [108, 82, 128, 146, N2], [111, 84, 132, 148, N0], [106, 90, 114, 148, N0]];
    for (const [ax, ay, bx, by, c] of folds) {
      const [x, y] = body(ax, ay);
      R.line(x, y, bx + w(bx * 0.1), by - hop, c);
      R.line(x + 1, y, bx + 1 + w(bx * 0.1), by - hop, c);
    }
    // warm light from the candles on the lining near the floor
    for (let y = 122; y < 152; y++) {
      for (let x = 26; x < 58; x++) {
        const d = Math.hypot((x - 30) * 0.9, y - 150);
        if (d < 13) R.set(x, y, d < 7 ? R1 : ((x + y) & 1) ? R1 : R0);
        else if (d < 23 && (((x + y) & 1) === 0 || d < 18)) R.set(x, y, R0);
      }
    }
    R.clip(false);
    R.stamp(RIM);
  }

  // a few cobbles to stand on
  function floor() {
    R.ellipse(84, 152, 56, 7.5, S0);
    R.clip(true);
    R.ellipse(88, 149, 44, 3.8, B1);
    R.ellipse(96, 148, 22, 2.2, B2);
    R.ellipse(36, 153, 20, 5, R1);
    R.ellipse(34, 154, 12, 3, O0);
    for (const [x, y, x2, y2] of [[42, 148, 50, 158], [62, 146, 58, 153], [58, 153, 80, 156], [86, 152, 92, 159], [108, 146, 114, 153], [114, 153, 138, 151], [124, 147, 128, 151]]) {
      R.line(x, y, x2, y2, N1);
    }
    R.clip(false);
    R.stamp(0, N0);
  }

  function foot(cx, cy, dir) {
    R.poly([cx - 5, cy - 9, cx + 5, cy - 9, cx + 6, cy - 1, cx - 6, cy - 1], F0);
    R.poly([cx - 6, cy - 5, cx + 6, cy - 5, cx + 12 + dir * 2, cy + 3, cx + 7 + dir, cy + 3, cx + 3 + dir, cy + 6,
      cx - 1 + dir, cy + 3, cx - 6 + dir, cy + 5, cx - 12 + dir * 2, cy + 3], F0);
    R.clip(true);
    for (const [a, b] of [[-4, -9], [0, 1], [4, 9]]) R.line(cx + a, cy - 4, cx + b + dir, cy + 3, F1);
    R.clip(false);
    R.stamp(F1);
    for (const x of [-10 + dir * 2, 2 + dir, 10 + dir * 2]) {
      const y = x > -3 && x < 5 ? cy + 5 : cy + 2;
      R.set(Math.round(cx + x), y, CLAW);
    }
    R.stamp(0, 0);
  }

  function torso() {
    R.poly(map([66, 62, 100, 62, 111, 82, 116, 108, 113, 129, 104, 141, 88, 145, 70, 143, 59, 132, 55, 110, 58, 82], body), N0);
    R.stamp(RIM);
    // belly
    R.poly(map([74, 70, 96, 70, 104, 86, 109, 108, 108, 126, 101, 138, 91, 143, 76, 142, 67, 132, 63, 114, 65, 94, 70, 80], body), B0);
    R.clip(true);
    let [x, y] = body(91, 104);
    R.ellipse(x, y, 20, 37, B1);
    [x, y] = body(93, 94);
    R.ellipse(x, y, 13, 26, B2);
    [x, y] = body(92, 82);
    for (let v = -15; v <= 15; v++) {
      for (let u = -10; u <= 10; u++) {
        const d = (u / 10) ** 2 + (v / 15) ** 2;
        if (d < 0.5 || (d < 0.95 && u % 2 === 0 && ((v + u) & 3) !== 0)) R.set(Math.round(x) + u, Math.round(y) + v, B3);
      }
    }
    // short vertical feather strokes, as in the painting
    const tick = [[78, 92, B2], [83, 87, B3], [99, 84, B3], [87, 104, B3], [103, 100, B2], [75, 108, B1], [96, 112, B3],
      [81, 119, B2], [102, 117, B1], [91, 125, B2], [72, 122, B1], [86, 133, B1], [98, 130, B2], [77, 99, B2], [94, 76, T2], [86, 79, B3]];
    for (const [ax, ay, c] of tick) { const [u, v] = body(ax, ay); R.line(u, v, u, v + 3, c); }
    R.clip(false);
    R.stamp(0, N1);
  }

  function capeFronts(s) {
    const w = (i, k = 1) => Math.sin(s.clock * 1.5 + i * 1.3 + 0.9) * s.sway * k;
    // left drape
    R.poly([...map([56, 74, 67, 86, 63, 108], body), 61 + lean * 0.2 + w(1, 0.5), 128 - hop, 56 + w(2), 140 - hop,
      46 + w(3, 1.6), 147 - hop, 33 + w(4, 2), 148 - hop, 41 + w(5), 126 - hop, ...map([45, 102, 49, 86], body)], N1);
    R.clip(true);
    R.line(...body(58, 92), 46 + w(3), 145 - hop, N2);
    R.line(...body(52, 96), 38 + w(4), 146 - hop, N0);
    R.clip(false);
    R.stamp(0);
    // right drape
    R.poly([...map([104, 80, 114, 88, 118, 108], body), 123 + w(6), 128 - hop, 131 + w(7, 2), 145 - hop,
      121 + w(8), 142 - hop, 113 + w(9, 0.6), 146 - hop, ...map([112, 122, 107, 100], body)], N1);
    R.clip(true);
    R.line(...body(111, 92), 122 + w(8), 141 - hop, N2);
    R.clip(false);
    R.stamp(RIM);
  }

  function rightFlipper(angle) {
    const [sx, sy] = body(108, 86);
    const f = rot(sx, sy, angle);
    const at = (pts) => map(pts, (x, y) => f(sx + x, sy + y));
    // cape sleeve hanging off the arm
    R.poly(at([-4, -5, 14, -5, 28, 1, 20, 9, 8, 14, -4, 16]), N1);
    R.clip(true);
    R.poly(at([2, 7, 18, 5, 12, 11, 4, 12]), N0);
    R.clip(false);
    R.stamp(RIM);
    R.poly(at([-4, -2, -2, -7, 16, -8, 29, -7, 39, -4, 43, -1, 43, 2, 40, 5, 33, 6, 14, 8, -1, 8, -4, 4]), N0);
    R.clip(true);
    R.poly(at([8, -6, 29, -5, 39, -1, 27, -2, 10, -2]), N3);
    R.poly(at([6, 3, 30, 2, 40, 3, 24, 7, 8, 7]), N1);
    R.clip(false);
    R.stamp(RIM);
  }

  function mantle(s) {
    const lift = s.perk * 1.5 + breath * 0.6;
    const flut = (i) => Math.sin(s.clock * 1.9 + i * 1.7) * s.sway * 0.55;
    const m = (pts) => map(pts, body);
    // left shoulder
    const L = [82, 71, 76, 62, 68, 58, 58, 63 - lift, 48, 73 - lift, 41, 85, 36 + flut(0), 97 + flut(1),
      44, 94, 47, 100 + flut(2), 54, 93, 59, 99 + flut(3), 65, 90, 71, 92 + flut(4), 74, 83, 80, 79];
    R.poly(m(L), N2);
    R.clip(true);
    for (const [ex, ey, i] of [[38, 94, 0], [47, 98, 1], [58, 97, 2], [70, 90, 3]]) {
      R.line(...body(78, 71), ...body(ex, ey + flut(i)), N0);
      R.line(...body(75, 70), ...body(ex - 4, ey - 4), N0);
      R.line(...body(77, 74), ...body(ex + 4, ey + 1), N3);
    }
    R.line(...body(72, 63), ...body(46, 80), N3);
    R.line(...body(70, 62), ...body(56, 68), RIM);
    R.clip(false);
    R.stamp(0);
    // right shoulder
    const Rr = [85, 71, 90, 62, 98, 58, 107, 64 - lift, 116, 75 - lift, 122, 86, 128 + flut(5), 98 + flut(6),
      119, 94, 115, 99 + flut(7), 110, 94, 104, 96 + flut(8), 99, 89, 94, 85, 90, 81, 86, 78];
    R.poly(m(Rr), N2);
    R.clip(true);
    for (const [ex, ey, i] of [[126, 96, 6], [116, 98, 7], [104, 95, 8], [95, 88, 9]]) {
      R.line(...body(89, 71), ...body(ex, ey + flut(i)), N0);
      R.line(...body(92, 70), ...body(ex + 4, ey - 5), N0);
      R.line(...body(90, 74), ...body(ex - 4, ey), N3);
    }
    R.line(...body(96, 62), ...body(119, 84), N3);
    R.clip(false);
    R.stamp(PALE);
    // pale trim on the two hems, and the clasp band
    const trim = (p, a, b, c) => { for (let i = a; i < b; i++) R.line(...body(p[i * 2], p[i * 2 + 1] - 1), ...body(p[i * 2 + 2], p[i * 2 + 3] - 1), c); };
    trim(L, 6, 12, N3);
    trim(Rr, 6, 12, RIM);
    R.line(...body(70, 59), ...body(79, 70), PALE);
    R.line(...body(96, 59), ...body(87, 70), PALE);
    R.stamp(0, 0);
  }

  function brooch(glint) {
    let [x, y] = body(83, 73);
    x = Math.round(x); y = Math.round(y);
    R.poly([x - 5, y + 3, x + 6, y + 3, x + 0.5, y + 13], S0);
    R.stamp(0);
    R.ellipse(x + 0.5, y + 0.5, 7.2, 7.2, S1);
    R.stamp(0);
    const art = ['..wwwww..', '.ws0w0sw.', 'w0sw0ws0w', 'ws0www0sw', 'w0ww0ww0w', 'ws0www0s.', 'w0sw0ws0.', '.ss0s0ss.', '..sssss..'];
    const col = { w: S2, s: S1, 0: S0 };
    art.forEach((row, j) => { for (let i = 0; i < 9; i++) if (row[i] !== '.') R.set(x - 4 + i, y - 4 + j, col[row[i]]); });
    R.set(x, y + 9, S2); R.set(x, y + 8, S1);
    R.set(x - 9, y - 1, S2); R.set(x - 9, y, S1); R.set(x + 9, y - 1, S2); R.set(x + 9, y, S1);
    if (glint) { R.set(x - 2, y - 3, WHITE); R.set(x - 3, y - 2, WHITE); }
    R.stamp(0, 0);
  }

  function head(s, H_) {
    const open = s.beak;
    const hinge = [99, 40];
    const up = rot(hinge[0], hinge[1], -open * 0.17);
    const low = rot(hinge[0], hinge[1], open * 0.62);
    const Hm = (pts) => map(pts, H_);
    const Up = (pts) => map(pts, (x, y) => H_(...up(x, y)));
    const Lo = (pts) => map(pts, (x, y) => H_(...low(x, y)));

    // open mouth behind both halves
    if (open > 0.06) {
      R.poly([...Up([97, 39, 118, 41]), ...Lo([117, 42, 97, 44])], MOUTH);
      R.stamp(0, 0);
    }
    // lower beak with the orange streak
    R.poly(Lo([95, 39, 112, 41, 123, 42, 119, 44, 109, 47, 96, 48]), BEAK);
    R.clip(true);
    R.poly(Lo([97, 41.5, 111, 41.5, 122, 42, 110, 45.5, 97, 45.5]), O1);
    R.line(...Lo([99, 42]), ...Lo([114, 42]), O2);
    R.clip(false);
    R.stamp(RIM);
    if (open > 0.45) { // tongue
      R.line(...Lo([100, 40]), ...Lo([108, 40]), R1);
      R.stamp(0, 0);
    }
    // upper beak
    R.poly(Up([94, 29, 104, 31, 115, 35, 124, 39, 127, 43, 122, 42, 110, 41.5, 95, 41.5]), BEAK);
    R.clip(true);
    R.line(...Up([101, 32]), ...Up([121, 39]), N3);
    R.line(...Up([104, 32]), ...Up([113, 35]), RIM);
    R.line(...Up([100, 40]), ...Up([115, 40]), O0);
    R.clip(false);
    R.stamp(0);

    // neck and skull share one layer, so the head stays one piece however it moves
    const top = map([70, 44, 75, 38, 88, 36, 97, 46], H_);
    R.poly([...top, ...map([99, 56, 104, 68, 106, 82, 62, 82, 64, 66, 69, 55], body)], N0);
    R.poly(Hm([66, 46, 65, 37, 67, 29, 72, 23, 79, 19, 87, 19, 94, 22, 99, 28, 102, 33, 101, 40, 100, 46, 95, 52, 86, 55, 74, 55, 68, 52]), N0);
    R.clip(true);
    R.poly(Hm([72, 26, 80, 21, 90, 22, 97, 28, 90, 25, 80, 24, 74, 30]), N1);
    R.line(...Hm([80, 20]), ...Hm([90, 21]), N3);
    R.line(...Hm([69, 36]), ...Hm([71, 29]), N2);
    // the blue-lit throat, running from under the chin down into the cape
    R.poly([...map([98, 45, 90, 52], H_), ...map([85, 62, 81, 70, 82, 84, 96, 84, 101, 70, 100, 58], body), ...map([101, 46], H_)], T0);
    R.poly([...map([95, 51], H_), ...map([89, 62, 86, 70, 86, 76, 92, 80, 98, 68, 97, 58], body)], T1);
    for (const [ax, ay, len, c] of [[93, 60, 6, T2], [90, 67, 6, T2], [96, 64, 5, T2], [88, 60, 4, T1], [99, 72, 4, T1]]) {
      const [x, y] = body(ax, ay);
      R.line(x, y, x - 1, y + len, c);
    }
    R.clip(false);
    R.stamp(RIM, INK);
    // star specks on the dark plumage
    for (const [ax, ay] of [[72, 40], [76, 47], [70, 33]]) R.set(...H_(ax, ay).map(Math.round), N3);
    // little feather tuft, raised when curious
    const t = s.perk;
    R.line(...Hm([79, 20]), ...Hm([75 - t, 16 - t * 3]), N2);
    R.line(...Hm([82, 19]), ...Hm([80 - t, 15 - t * 3]), N1);
    R.stamp(0, 0);
  }

  // The eye is stamped as a crisp sprite so rotation never mangles it.
  function eye(s, H_) {
    let [cx, cy] = H_(91.5, 32);
    cx = Math.round(cx); cy = Math.round(cy);
    const open = s.lid;
    const dim = s.dim;
    const lx = Math.round(s.lookX), ly = Math.round(s.lookY);
    if (s.happy) {
      for (const [dx, dy] of [[-4, 2], [-3, 0], [-2, -1], [-1, -2], [0, -2], [1, -2], [2, -1], [3, 0], [4, 2]]) {
        R.set(cx + dx, cy + dy, E2); R.set(cx + dx, cy + dy + 1, E1);
      }
      R.stamp(0, 0);
      return;
    }
    if (open < 0.16) {
      // closed: a soft lash curve
      const c = dim ? N3 : RIM;
      for (const [dx, dy] of [[-4, 0], [-3, 1], [-2, 2], [-1, 2], [0, 2], [1, 2], [2, 1], [3, 0]]) R.set(cx + dx, cy + dy, c);
      R.stamp(0, 0);
      return;
    }
    const r = 5.3;
    const cut = cy - 5 + Math.round((1 - open) * 9); // lid line
    for (let y = -6; y <= 6; y++) {
      for (let x = -6; x <= 6; x++) {
        const d = Math.hypot(x, y);
        if (d > r + 0.5 || cy + y < cut) continue;
        let c;
        if (d > r - 0.6) c = dim ? N2 : E0;
        else {
          const di = Math.hypot(x - lx, y - ly);
          if (di < 2.0) c = dim ? E0 : INK;              // pupil
          else if (y - ly > 1) c = dim ? N3 : E2;       // lit lower iris
          else c = dim ? N2 : E1;
        }
        R.set(cx + x, cy + y, c);
      }
    }
    // catch lights
    const gx = cx - 2 + lx, gy = cy - 2 + ly;
    if (!dim) {
      for (const [x, y] of [[0, 0], [1, 0], [0, 1], [1, 1]]) if (gy + y >= cut) R.set(gx + x, gy + y, WHITE);
      if (cy + 2 + ly >= cut) R.set(cx + 2 + lx, cy + 2 + ly, WHITE);
      if (s.spark && gy - 1 >= cut) R.set(gx + 2, gy - 1, WHITE);
    } else if (gy >= cut) R.set(gx, gy, S1);
    if (open < 0.93) for (let x = -5; x <= 5; x++) R.set(cx + x, cut - 1, x > -5 && x < 5 ? RIM : N2);
    R.stamp(0, 0);
  }

  function card(cx, cy, angle, spin, hot) {
    const c = Math.cos(spin);
    const sx = Math.max(0.24, Math.abs(c));
    const f = rot(cx, cy, angle);
    const q = (x, y, w, h) => map([-w, -h, w, -h, w, h, -w, h], (u, v) => f(cx + u * sx + x * sx, cy + v + y));
    R.poly(q(0, 0, 8, 11.5), O0);
    R.stamp(0, INK);
    R.poly(q(0, 0, 6.8, 10.3), hot ? YEL : O2);
    R.poly(q(0, 0, 5.4, 8.9), O1);
    if (c >= 0) {
      // glowing rune
      const at = (pts) => map(pts, (u, v) => f(cx + u * sx, cy + v));
      R.poly(at([0, -6.5, 4, 0, 0, 6.5, -4, 0]), O2);
      R.poly(at([0, -4, 2.5, 0.5, 0, 3.5, -2.5, 0.5]), YEL);
      R.poly(at([0, -1.5, 1.2, 1, 0, 2.2, -1.2, 1]), WHITE);
      for (const [u, v] of [[-4, -7.5], [4, -7.5], [-4, 7.5], [4, 7.5]]) R.set(...f(cx + u * sx, cy + v).map(Math.floor), YEL);
    } else {
      R.poly(q(0, 0, 3.4, 6.6), O0);
      R.poly(q(0, 0, 2, 5), O2);
      R.poly(q(0, 0, 0.9, 3), O0);
    }
    R.stamp(0, 0);
  }

  function leftFlipper(hold) {
    // hold 1: cradling the card against the belly. 0: dropped open while the card floats.
    const d = smooth(clamp(1 - hold));
    const cradle = [52, 82, 60, 90, 59, 101, 64, 106, 74, 104, 81, 108, 80, 112, 72, 117, 60, 119, 50, 113, 45, 101, 46, 90];
    const raised = [55, 80, 60, 92, 53, 96, 44, 94, 34, 86, 27, 76, 22, 67, 27, 66, 34, 73, 41, 75, 47, 75, 52, 77];
    const pts = cradle.map((v, i) => lerp(v, raised[i], d));
    R.poly(map(pts, body), N0);
    R.clip(true);
    const mid = (a, b, c, e) => R.line(...body(lerp(a, c, d), lerp(b, e, d)), ...body(lerp(a + 1, c + 1, d), lerp(b, e, d)), N2);
    for (let i = 0; i < 8; i++) mid(48 + i * 3.2, 101 + i * 1.6, 29 + i * 3.4, 74 + i * 2.6);
    R.clip(false);
    R.stamp(d > 0.5 ? RIM : 0, INK);
    for (let i = 8; i < 11; i++) R.line(...body(pts[i * 2] + 1, pts[i * 2 + 1] - 1), ...body(pts[i * 2 + 2] + 1, pts[i * 2 + 3] - 1), N3);
    R.stamp(0, 0);
    // warm light under the card
    if (hold > 0.94) {
      R.line(...body(63, 106), ...body(73, 104), O0);
      R.line(...body(74, 105), ...body(79, 108), R1);
      R.stamp(0, 0);
    }
  }

  function candle(x, base, h) {
    R.poly([x - 3, base - h, x + 3, base - h, x + 3, base, x - 3, base], O1);
    R.clip(true);
    R.line(x - 1, base - h, x - 1, base, YEL);
    R.line(x + 1, base - h, x + 1, base, O2);
    R.clip(false);
    R.poly([x - 4, base - 1, x + 4, base - 1, x + 5, base + 2, x - 5, base + 2], O0);
    R.stamp(0, R0);
  }
  function flame(x, y, f) {
    R.set(x, y, YEL); R.set(x, y - 1, WHITE); R.set(x - 1, y - 1, O2); R.set(x + 1, y - 1, O2);
    R.set(x, y - 2, YEL); R.set(x + (f > 1 ? 1 : 0), y - 3, O2); R.set(x, y - 3, O2);
    if (f > 0) R.set(x + (f > 1 ? 1 : 0), y - 4, O1);
    R.stamp(0, 0);
  }

  // s: fully resolved pose for this frame
  function paint(s) {
    R.clear();
    lean = s.lean; breath = s.breathe; hop = s.hop;
    const headPivot = rot(84, 56, s.tilt);
    const H_ = (x, y) => {
      const [u, v] = headPivot(x, y);
      const [bx, by] = body(84, 56);
      return [u + bx - 84 + s.hx, v + by - 56 + s.hy];
    };

    floor();
    backCape(s);
    candle(17, 150, 9); candle(141, 151, 12); candle(149, 152, 6);
    flame(17, 140, s.fl[0]); flame(141, 138, s.fl[1]); flame(149, 145, s.fl[2]);
    torso();
    capeFronts(s);
    foot(70 + s.footLx, 145 - s.footL, -1);
    foot(99 + s.footRx, 146 - s.footR, 1);
    if (s.wing > -0.35) rightFlipper(s.wing);
    head(s, H_);
    mantle(s);
    if (s.wing <= -0.35) rightFlipper(s.wing); // raised: in front of the shoulder
    brooch(s.glint);

    // card: in the flipper, or floating beside him
    const fl = smooth(s.float);
    const [hx, hy] = body(75, 100);
    const fx = 30 + Math.sin(s.clock * 1.3) * 2.5, fy = 47 + Math.sin(s.clock * 2.1) * 3;
    const cx = lerp(hx, fx, fl), cy = lerp(hy, fy, fl) - Math.sin(fl * Math.PI) * 6;
    const ang = lerp(0.14, Math.sin(s.clock * 0.9) * 0.16, fl);
    eye(s, H_);
    if (fl < 0.35) { card(cx, cy, ang, s.spin, s.hot); leftFlipper(1 - fl); }
    else { leftFlipper(1 - fl); card(cx, cy, ang, s.spin, true); }

    const [ex, ey] = H_(91.5, 32);
    const [bx, by] = body(83, 73);
    return { cardX: cx, cardY: cy, eyeX: Math.round(ex), eyeY: Math.round(ey), broochX: bx, broochY: by };
  }

  return { R, paint };
}

// ---------------------------------------------------------------- light on the RGBA buffer
// Alpha-composites a banded glow; works over transparent pixels so any page colour shows through.
function glow(px, cx, cy, rx, ry, r, g, b, alpha, behind = false, steps = 4) {
  if (alpha <= 0.01) return;
  const x0 = Math.max(0, Math.floor(cx - rx)), x1 = Math.min(W - 1, Math.ceil(cx + rx));
  const y0 = Math.max(0, Math.floor(cy - ry)), y1 = Math.min(H - 1, Math.ceil(cy + ry));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = (x + 0.5 - cx) / rx, dy = (y + 0.5 - cy) / ry;
      const d = 1 - (dx * dx + dy * dy);
      if (d <= 0) continue;
      const i = (y * W + x) * 4;
      const da = px[i + 3] / 255;
      if (behind && da === 1) continue;
      const a = alpha * Math.ceil(d * steps) / steps;
      const oa = a + da * (1 - a);
      px[i] = (r * a + px[i] * da * (1 - a)) / oa;
      px[i + 1] = (g * a + px[i + 1] * da * (1 - a)) / oa;
      px[i + 2] = (b * a + px[i + 2] * da * (1 - a)) / oa;
      px[i + 3] = oa * 255;
    }
  }
}
function dot(px, x, y, r, g, b, a) {
  x |= 0; y |= 0;
  if (x < 0 || y < 0 || x >= W || y >= H) return;
  const i = (y * W + x) * 4;
  const da = px[i + 3] / 255, oa = a + da * (1 - a);
  if (oa <= 0) return;
  px[i] = (r * a + px[i] * da * (1 - a)) / oa;
  px[i + 1] = (g * a + px[i + 1] * da * (1 - a)) / oa;
  px[i + 2] = (b * a + px[i + 2] * da * (1 - a)) / oa;
  px[i + 3] = oa * 255;
}

// ---------------------------------------------------------------- mount
export function mountPixelPenguin(host) {
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Archmage penguin avatar, waiting');
  Object.assign(canvas.style, {
    display: 'block', width: '100%', height: '100%', objectFit: 'contain', objectPosition: '50% 100%',
    imageRendering: 'pixelated', background: 'transparent',
  });
  host.appendChild(canvas);
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(W, H);
  const px = image.data;
  const px32 = new Uint32Array(px.buffer);
  const painter = createPainter();

  // moonlight behind and the shadow underfoot, rendered once
  const backdrop = new Uint8ClampedArray(W * H * 4);
  glow(backdrop, 92, 70, 68, 68, 80, 160, 255, 0.24, false, 14);
  glow(backdrop, 100, 50, 38, 38, 150, 210, 255, 0.14, false, 9);
  glow(backdrop, 84, 153, 68, 8, 8, 10, 40, 0.4);
  for (const [x, y] of [[132, 22], [44, 24], [142, 62], [22, 70]]) {
    dot(backdrop, x, y, 200, 230, 255, 0.9);
    for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) dot(backdrop, x + a, y + b, 130, 190, 255, 0.5);
  }

  const motionQuery = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  let reduced = !!(motionQuery && motionQuery.matches);

  let state = 'check';
  let levelIn = 0, micIn = 0, env = 0, mic = 0;
  const cur = { ...POSE.check };
  let lid = POSE.check.eye;
  let clock = 0, breathPhase = 0, last = 0, lastPaint = 0, raf = 0, dead = false;
  let age = 0, stateAge = 0;
  let nextBlink = rand(1.5, 3), blinkT = -1, doubleBlink = false;
  let nextIdle = rand(4, 8), idle = null;
  let gesture = null, nextGesture = 1.2;
  let spin = 0, emberDebt = 0, zDebt = 0;
  let onScreen = true, reducedKey = '';
  const embers = [];
  const zs = [];

  function ember(x, y, vx, vy, life) {
    if (embers.length < 48) embers.push({ x, y, vx, vy, life, age: 0, ph: rand(0, TAU) });
  }

  function step(dt) {
    age += dt; stateAge += dt;
    const P = POSE[state];
    // loudness: open fast, close slower
    env = approach(env, state === 'speaking' ? levelIn : 0, dt, levelIn > env ? 0.022 : 0.08);
    mic = approach(mic, state === 'listening' ? micIn : 0, dt, micIn > mic ? 0.05 : 0.22);

    if (reduced) {
      Object.assign(cur, POSE[state]);
    } else {
      clock += dt;
      for (const k in P) cur[k] = approach(cur[k], P[k], dt, k === 'float' ? 0.22 : k === 'eye' ? 0.14 : 0.2);
      breathPhase += dt * cur.breath * TAU;
    }

    // blinking at uneven times
    nextBlink -= dt;
    if (nextBlink <= 0 && blinkT < 0) {
      blinkT = 0;
      doubleBlink = !doubleBlink && Math.random() < 0.18;
      nextBlink = doubleBlink ? 0.3 : rand(1.6, state === 'listening' ? 4 : 6.5);
    }
    let blink = 1;
    if (blinkT >= 0) {
      blinkT += dt;
      const d = state === 'check' ? 0.34 : 0.16;
      blink = Math.abs(blinkT / d * 2 - 1);
      if (blinkT >= d) { blinkT = -1; blink = 1; }
    }
    lid = Math.min(1, cur.eye) * blink;
    // drowsy head nods while waiting
    if (state === 'check' && !reduced) lid *= 1 - 0.55 * Math.max(0, Math.sin(clock * 0.55)) ** 6;

    if (reduced) { gesture = null; idle = null; embers.length = 0; zs.length = 0; spin = 0; return; }

    // card spin: steady while floating, settles face-up in the flipper
    if (state === 'thinking') spin += dt * 4.2;
    else {
      const rest = Math.round(spin / TAU) * TAU;
      spin = approach(spin, rest, dt, 0.12);
    }

    // conversational gestures
    if (state === 'speaking') {
      nextGesture -= dt * (0.35 + Math.min(1, env * 2));
      if (nextGesture <= 0 && !gesture) {
        gesture = { t: 0, dur: rand(1.0, 1.7), amp: rand(0.35, 0.72), beats: Math.random() < 0.5 ? 1 : 2 };
        nextGesture = rand(1.6, 3.6);
      }
    }
    if (gesture && (gesture.t += dt) >= gesture.dur) gesture = null;

    // little things he does on his own
    nextIdle -= dt;
    if (!idle && nextIdle <= 0 && state !== 'muted' && state !== 'thinking') {
      const kinds = state === 'speaking' ? ['shuffle'] : state === 'check' ? ['flip', 'shuffle', 'peek', 'ruffle'] : ['flip', 'shuffle', 'ruffle'];
      idle = { kind: kinds[(Math.random() * kinds.length) | 0], t: 0, dur: 0 };
      idle.dur = { flip: 0.9, shuffle: 1.1, peek: 2.0, ruffle: 0.8 }[idle.kind];
      nextIdle = rand(5, 12);
    }
    if (idle && (idle.t += dt) >= idle.dur) idle = null;

    // embers
    emberDebt += dt * cur.embers;
    while (emberDebt >= 1) {
      emberDebt -= 1;
      if (cur.float > 0.5 && Math.random() < 0.6) ember(30 + rand(-10, 10), 50 + rand(-6, 14), rand(-3, 3), rand(-16, -7), rand(0.7, 1.6));
      else ember(Math.random() < 0.5 ? rand(6, 40) : rand(124, 156), rand(136, 152), rand(-3, 3), rand(-22, -9), rand(1.4, 3.4));
    }
    for (let i = embers.length - 1; i >= 0; i--) {
      const e = embers[i];
      e.age += dt;
      e.x += (e.vx + Math.sin(clock * 3 + e.ph) * 5) * dt;
      e.y += e.vy * dt;
      if (e.age >= e.life) embers.splice(i, 1);
    }
    // snoozing
    if (state === 'check' && stateAge > 2.5) {
      zDebt += dt;
      if (zDebt > 1.5 && zs.length < 3) { zDebt = 0; zs.push({ age: 0 }); }
    }
    for (let i = zs.length - 1; i >= 0; i--) if ((zs[i].age += dt * (state === 'check' ? 1 : 4)) > 3.6) zs.splice(i, 1);
  }

  function pose() {
    let { lean, hx, hy, tilt, wing } = cur;
    let spinNow = spin, footL = 0, footR = 0, footLx = 0, footRx = 0, hop = 0, ruffle = 0;
    let lookX = cur.lookX, lookY = cur.lookY, lidNow = lid, happy = false;
    if (!reduced) {
      // voice: head bob
      hy -= env * 2.6;
      tilt -= env * 0.07 - Math.sin(clock * 2.3) * env * 0.09;
      if (state === 'listening') {
        hy += mic * 1.6; hx += mic * 1.5; lean += mic * 1.2;
        tilt += Math.sin(clock * 0.8) * 0.045;
      }
      if (state === 'thinking') { tilt += Math.sin(clock * 0.9) * 0.05; lookX = Math.sin(clock * 0.7) > 0 ? 1 : -1; }
      if (state === 'check') { const nod = Math.max(0, Math.sin(clock * 0.55)) ** 6; hy += nod * 2.5; tilt += nod * 0.1; }
      if (gesture) {
        const k = Math.sin(Math.PI * gesture.t / gesture.dur);
        wing = lerp(wing, 0.6 - gesture.amp + Math.sin(gesture.t * gesture.beats * 7) * 0.14, smooth(k));
        tilt -= k * 0.05;
      }
      if (idle) {
        const k = idle.t / idle.dur, bell = Math.sin(Math.PI * k);
        if (idle.kind === 'flip') spinNow += smooth(k) * TAU;
        if (idle.kind === 'shuffle') {
          footL = Math.max(0, Math.sin(k * TAU * 2)) * 4; footR = Math.max(0, -Math.sin(k * TAU * 2)) * 4;
          footLx = -bell * 2; footRx = bell * 2; lean += Math.sin(k * TAU * 2) * 1.8;
        }
        if (idle.kind === 'peek') { tilt -= bell * 0.16; hx += bell * 2; lidNow = Math.max(lidNow, bell * 0.95 * (blinkT < 0 ? 1 : 0)); lookX = 1; }
        if (idle.kind === 'ruffle') { happy = k > 0.15 && k < 0.85; ruffle = Math.sin(k * TAU * 5) * bell; lean += ruffle * 1.2; wing -= Math.abs(ruffle) * 0.25; }
      }
      // hello wave on first appearing
      if (age < 2.3) {
        const k = smooth(clamp(age / 0.35)) * smooth(clamp((2.3 - age) / 0.45));
        wing = lerp(wing, -0.82 + Math.sin(age * 11) * 0.3, k);
        lidNow = lerp(lidNow, blinkT < 0 ? 1 : lidNow, k);
        tilt = lerp(tilt, -0.1, k);
        happy = age > 0.5 && age < 1.7;
        hop = age > 0.1 && age < 0.55 ? Math.sin((age - 0.1) / 0.45 * Math.PI) * 4 : 0;
      }
    }
    return {
      clock: reduced ? 0 : clock,
      lean, hx, hy, tilt, wing, hop, footL, footR, footLx, footRx,
      sway: reduced ? 0 : cur.sway + Math.abs(ruffle) * 2,
      perk: cur.perk + (reduced ? 0 : mic * 0.6),
      breathe: reduced ? 0 : Math.sin(breathPhase) * (state === 'muted' || state === 'check' ? 1.25 : 0.8),
      beak: state === 'speaking' ? (env < 0.08 ? 0 : Math.round(Math.pow(env, 0.75) * 8) / 8) : 0,
      lid: state === 'muted' ? Math.min(lidNow, 0.45) : lidNow,
      dim: state === 'muted', happy,
      lookX, lookY,
      spark: mic > 0.25,
      float: cur.float, spin: spinNow,
      hot: state === 'thinking' || env > 0.6,
      glint: !reduced && clock % 5.3 < 0.22,
      fl: reduced ? [1, 1, 1] : [(clock * 7.3 | 0) % 3, (clock * 6.1 + 1 | 0) % 3, (clock * 8.2 + 2 | 0) % 3],
    };
  }

  function render() {
    const s = pose();
    const a = painter.paint(s);
    const main = painter.R.main;
    px.set(backdrop);
    for (let i = 0; i < main.length; i++) if (main[i]) px32[i] = PAL[main[i]];

    const flick = reduced ? 0 : Math.sin(clock * 13) * 0.02 + Math.sin(clock * 7.7) * 0.02;
    glow(px, 17, 139, 13, 13, 255, 140, 40, 0.22 + flick);
    glow(px, 143, 138, 15, 15, 255, 140, 40, 0.22 - flick);
    // the card lights whatever is near it
    glow(px, a.cardX, a.cardY, 20, 22, 255, 150, 40, (s.hot ? 0.34 : 0.22) + flick);
    if (s.float > 0.4) {
      glow(px, a.cardX, a.cardY, 30, 30, 255, 180, 70, 0.2 * s.float, true);
      for (let i = 0; i < 7; i++) {
        const t = clock * 2.2 + i * TAU / 7;
        dot(px, a.cardX + Math.cos(t) * 17, a.cardY + Math.sin(t) * 7 + 3, 255, 225, 130, (Math.sin(t) > 0 ? 1 : 0.45) * s.float);
      }
    } else {
      for (let i = 0; i < 6; i++) {
        const t = s.clock * (0.6 + i * 0.13) + i * 1.9;
        if (Math.sin(t * 3) > 0.1) dot(px, a.cardX + Math.cos(t) * (10 + (i % 3)), a.cardY + Math.sin(t * 1.4) * 12, 255, 200, 90, 0.9);
      }
    }
    if (!s.dim && s.lid > 0.25) {
      const g = clamp(cur.glow * 0.34 + mic * 0.5 + env * 0.1);
      glow(px, a.eyeX + 0.5, a.eyeY + 0.5, 10 + mic * 5, 10 + mic * 5, 60, 150, 255, g * s.lid);
      if (mic > 0.3 && !reduced) {
        const n = 2 + Math.round(mic * 4);
        for (let i = 1; i <= n; i++) {
          dot(px, a.eyeX + 6 + i, a.eyeY - 2 - (i >> 1), 150, 220, 255, 1 - i / (n + 2));
          dot(px, a.eyeX - 6 - i, a.eyeY - (i >> 2), 150, 220, 255, 1 - i / (n + 2));
        }
      }
    }
    // sound rings reaching him while the user talks
    if (mic > 0.08 && !reduced) {
      for (let k = 0; k < 3; k++) {
        const p = reduced ? k / 3 : (clock * 1.6 + k / 3) % 1;
        const rad = 25 - p * 14, al = clamp(mic * 1.6) * Math.sin(p * Math.PI);
        for (let t = -0.6; t <= 0.6; t += 1.2 / rad) dot(px, 132 + Math.cos(t) * rad - 8, 46 + Math.sin(t) * rad, 110, 190, 255, al);
      }
    }
    if (s.glint) glow(px, a.broochX, a.broochY, 7, 7, 220, 235, 255, 0.45);

    for (const e of embers) {
      const k = e.age / e.life;
      const al = k < 0.15 ? k / 0.15 : 1 - (k - 0.15) / 0.85;
      const [r, g, b] = k < 0.3 ? [255, 235, 140] : k < 0.65 ? [255, 140, 40] : [215, 60, 45];
      dot(px, e.x, e.y, r, g, b, al);
      if (e.ph > 4.6 && k < 0.6) { dot(px, e.x + 1, e.y, r, g, b, al * 0.6); dot(px, e.x, e.y + 1, r, g, b, al * 0.6); }
    }
    for (const z of zs) {
      const k = z.age / 3.6, n = k < 0.35 ? 3 : k < 0.7 ? 4 : 5;
      const x = Math.round(114 + k * 24 + Math.sin(z.age * 2.5) * 2), y = Math.round(27 - k * 22);
      const al = Math.min(1, (1 - k) * 2);
      for (let i = 0; i < n; i++) {
        for (const [u, v] of [[i, 0], [i, n - 1], [n - 1 - i, i]]) {
          dot(px, x + u + 1, y + v + 1, 8, 16, 60, al * 0.8);
          dot(px, x + u, y + v, 150, 205, 255, al);
        }
      }
    }
    ctx.putImageData(image, 0, 0);
  }

  const visible = () => !dead && !document.hidden && onScreen && host.isConnected;

  function frame(now) {
    raf = 0;
    if (!visible()) return;
    raf = requestAnimationFrame(frame);
    // 60 fps while there is a voice to follow, 30 otherwise
    const busy = state === 'speaking' || mic > 0.05 || age < 2.5;
    if (now - lastPaint < (busy ? 14 : 31)) return;
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 1 / 60;
    last = now; lastPaint = now;
    // visibility:hidden does not reach the IntersectionObserver
    if (host.checkVisibility && !host.checkVisibility({ visibilityProperty: true })) return;
    step(dt);
    if (reduced) { // still pose: repaint only when the beak or eye changes
      const s = pose();
      const key = `${state}|${s.beak}|${Math.round(s.lid * 10)}|${Math.round(mic * 6)}`;
      if (key === reducedKey) return;
      reducedKey = key;
    }
    render();
  }

  function wake() {
    if (dead) return;
    if (visible()) {
      if (!raf) { last = 0; lastPaint = -1e9; reducedKey = ''; raf = requestAnimationFrame(frame); }
    } else if (raf) { cancelAnimationFrame(raf); raf = 0; }
  }

  const onVisibility = () => wake();
  const onMotion = () => { reduced = motionQuery.matches; reducedKey = ''; wake(); };
  document.addEventListener('visibilitychange', onVisibility);
  motionQuery?.addEventListener?.('change', onMotion);
  const io = window.IntersectionObserver
    ? new IntersectionObserver((entries) => { onScreen = entries[entries.length - 1].isIntersecting; wake(); })
    : null;
  io?.observe(host);

  step(0);
  render();
  wake();

  return {
    setState(name) {
      if (dead || !POSE[name] || name === state) return;
      state = name; stateAge = 0; gesture = null; idle = null; zDebt = 0;
      nextGesture = 0.7;
      if (name !== 'muted') blinkT = 0; // a blink covers the change of mood
      if (name !== 'check') age = Math.max(age, 2.3);
      const label = { check: 'waiting', listening: 'listening', thinking: 'thinking', speaking: 'speaking', muted: 'muted' }[name];
      canvas.setAttribute('aria-label', `Archmage penguin avatar, ${label}`);
      wake();
    },
    setLevel(x) { levelIn = clamp(+x || 0); },
    setMic(x) { micIn = clamp(+x || 0); },
    destroy() {
      if (dead) return;
      dead = true;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      document.removeEventListener('visibilitychange', onVisibility);
      motionQuery?.removeEventListener?.('change', onMotion);
      io?.disconnect();
      embers.length = 0; zs.length = 0;
      canvas.remove();
    },
  };
}

/** A small 3D penguin for the voice page. Built from code, no model files.
 *  mountPenguin(host) -> { setState(name), setLevel(x), setMic(x), setOutfit(name), destroy() }
 *  States: check, listening, thinking, speaking, muted. setLevel: loudness of his own voice. setMic: loudness of yours. */
import * as THREE from "../vendor/three.module.min.js";

const { sin, cos, abs, max, min, PI, exp } = Math;
const smooth = (a, b, x) => { const t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const INK = 0x1b2233, CREAM = 0xfff6e6, GOLD = 0xffb52e, BEAK = 0xff8a1f, RED = 0xd8323c;
export const OUTFITS = ["scarf", "crown", "explorer", "none"];

function paint(geo, colorAt) {
  const p = geo.attributes.position, out = new Float32Array(p.count * 3), c = new THREE.Color();
  for (let i = 0; i < p.count; i += 1) { colorAt(c, p.getX(i), p.getY(i), p.getZ(i)); out.set([c.r, c.g, c.b], i * 3); }
  geo.setAttribute("color", new THREE.BufferAttribute(out, 3));
  return geo;
}

export function mountPenguin(host) {
  const still = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.42;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const canvas = renderer.domElement; canvas.className = "avatar-canvas"; canvas.setAttribute("aria-hidden", "true"); host.appendChild(canvas);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(27, 1, 0.1, 30);
  camera.position.set(0, 1.62, 7.1); camera.lookAt(0, 1.17, 0);

  scene.add(new THREE.HemisphereLight(0xcfe6ff, 0x6a7fa8, 1.5));
  const key = new THREE.DirectionalLight(0xffe2b8, 2.6); key.position.set(2.6, 4.2, 4); key.castShadow = true; key.shadow.mapSize.set(1024, 1024); key.shadow.radius = 6; key.shadow.bias = -0.0006;
  Object.assign(key.shadow.camera, { left: -2, right: 2, top: 3, bottom: -1 }); scene.add(key);
  const rim = new THREE.DirectionalLight(0x7cc4ff, 3.2); rim.position.set(-3, 3, -3.4); scene.add(rim);
  const glow = new THREE.PointLight(0x6db8ff, 0, 5); glow.position.set(0, 1.6, 2.2); scene.add(glow);

  const trash = [], own = (x) => (trash.push(x), x);
  const fuzzy = (extra = {}) => own(new THREE.MeshPhysicalMaterial({ roughness: 0.72, sheen: 0.55, sheenRoughness: 0.5, sheenColor: new THREE.Color(0x9fc4ff), ...extra }));
  const mesh = (geo, mat, parent, p = [0, 0, 0], s = [1, 1, 1], r = [0, 0, 0]) => {
    const m = new THREE.Mesh(own(geo), mat); m.position.set(...p); m.scale.set(...s); m.rotation.set(...r); m.castShadow = true; parent.add(m); return m;
  };
  const ink = fuzzy({ color: INK }), orange = own(new THREE.MeshStandardMaterial({ color: BEAK, roughness: 0.42 })), red = fuzzy({ color: RED, sheenColor: new THREE.Color(0xffb0a0) }), gold = own(new THREE.MeshStandardMaterial({ color: 0xffc63d, metalness: 0.75, roughness: 0.28 })), leather = own(new THREE.MeshStandardMaterial({ color: 0x7a4a24, roughness: 0.7 }));
  const inkC = new THREE.Color(INK), cream = new THREE.Color(CREAM), goldC = new THREE.Color(GOLD);

  // a patch of ice
  const ice = mesh(new THREE.CylinderGeometry(0.98, 1.04, 0.1, 64), own(new THREE.MeshPhysicalMaterial({ color: 0xa9dbff, roughness: 0.22, clearcoat: 0.7, transparent: true, opacity: 0.9 })), scene, [0, -0.07, 0]); ice.receiveShadow = true; ice.castShadow = false;

  const bird = new THREE.Group(); scene.add(bird);
  const torso = new THREE.Group(); bird.add(torso);
  const prof = [[0, 0.05], [0.3, 0.05], [0.5, 0.13], [0.63, 0.32], [0.68, 0.56], [0.655, 0.82], [0.58, 1.06], [0.49, 1.27], [0.42, 1.45], [0.3, 1.6], [0, 1.66]].map(([x, y]) => new THREE.Vector2(x, y));
  const body = paint(new THREE.LatheGeometry(new THREE.SplineCurve(prof).getPoints(80), 128), (c, x, y, z) => {
    const side = abs(Math.atan2(x, z)), edge = 0.98 - 0.32 * smooth(0.85, 1.5, y) - 0.3 * smooth(0.28, 0.05, y);
    c.copy(cream).lerp(goldC, 0.8 * smooth(0.95, 1.42, y)).lerp(inkC, smooth(edge - 0.06, edge + 0.06, side));
  }); body.computeVertexNormals();
  mesh(body, fuzzy({ vertexColors: true }), torso).receiveShadow = true;
  mesh(new THREE.SphereGeometry(0.2, 24, 16), ink, torso, [0, 0.2, -0.62], [0.7, 0.42, 1.1], [0.35, 0, 0]);

  const head = new THREE.Group(); head.position.set(0, 1.56, 0.02); torso.add(head);
  const skull = paint(new THREE.SphereGeometry(0.54, 128, 96), (c, x, y, z) => {
    // heart-shaped face: two round lobes over the eyes and a soft chin
    const lobe = min(Math.hypot((abs(x) - 0.17) / 0.215, (y - 0.06) / 0.235), Math.hypot(x / 0.3, (y + 0.13) / 0.24)), face = z > 0 ? 1 - smooth(0.93, 1.05, lobe) : 0;
    const cheek = 1 - smooth(0.1, 0.25, Math.hypot(abs(x) - 0.45, y + 0.13, (z - 0.2) * 0.8));
    c.copy(inkC).lerp(goldC, cheek).lerp(cream, face);
  });
  mesh(skull, fuzzy({ vertexColors: true }), head, [0, 0.38, 0], [1.04, 0.95, 0.98]);
  for (const [x, tilt, h] of [[-0.05, 0.5, 0.17], [0, 0.02, 0.23], [0.055, -0.5, 0.16]]) mesh(new THREE.ConeGeometry(0.046, h, 12), ink, head, [x, 0.93, -0.03], [1, 1, 1], [-0.25, 0, tilt]);

  const eyeMat = own(new THREE.MeshPhysicalMaterial({ color: 0x10131c, roughness: 0.08, clearcoat: 1 })), white = own(new THREE.MeshBasicMaterial({ color: 0xffffff })), blushMat = own(new THREE.MeshBasicMaterial({ color: 0xff8f8f, transparent: true, opacity: 0.35, depthWrite: false }));
  const eyes = [-1, 1].map((s) => {
    const g = new THREE.Group(); g.position.set(s * 0.185, 0.45, 0.475); g.rotation.y = s * 0.3; head.add(g);
    const ball = mesh(new THREE.SphereGeometry(0.088, 32, 24), eyeMat, g, [0, 0, 0], [0.92, 1.12, 0.5]);
    const shine = new THREE.Group(); g.add(shine); mesh(new THREE.SphereGeometry(0.027, 12, 10), white, shine, [0.026, 0.04, 0.043]); mesh(new THREE.SphereGeometry(0.013, 10, 8), white, shine, [-0.028, -0.032, 0.041]);
    const brow = mesh(new THREE.CapsuleGeometry(0.012, 0.075, 6, 10), ink, head, [s * 0.185, 0.6, 0.47], [1, 1, 1], [0, 0, PI / 2]);
    const blush = mesh(new THREE.CircleGeometry(0.06, 24), blushMat, head, [s * 0.285, 0.29, 0.468], [1, 0.62, 1], [0.12, s * 0.56, 0]); blush.castShadow = false;
    return { g, ball, shine, brow, s };
  });
  const beak = new THREE.Group(); beak.position.set(0, 0.31, 0.47); head.add(beak);
  mesh(new THREE.SphereGeometry(0.1, 32, 20), own(new THREE.MeshStandardMaterial({ color: 0x7c1f2a, roughness: 0.6 })), beak, [0, -0.02, 0.035], [0.95, 0.5, 1.15]);
  const upper = mesh(new THREE.SphereGeometry(0.1, 32, 20, 0, PI * 2, 0, PI / 2), orange, beak, [0, 0, 0.04], [1.25, 0.8, 1.8]);
  const jaw = new THREE.Group(); beak.add(jaw); mesh(new THREE.SphereGeometry(0.1, 32, 20, 0, PI * 2, PI / 2, PI / 2), orange, jaw, [0, -0.004, 0.05], [1.12, 0.62, 1.55]);

  const wings = [-1, 1].map((s) => {
    const g = new THREE.Group(); g.position.set(s * 0.5, 1.2, 0); torso.add(g);
    mesh(new THREE.SphereGeometry(0.4, 32, 24), ink, g, [s * 0.05, -0.36, 0.02], [0.2, 1.05, 0.5]); return { g, s };
  });
  const feet = [-1, 1].map((s) => {
    const g = new THREE.Group(); g.position.set(s * 0.27, 0.03, 0.3); g.rotation.y = s * 0.25; bird.add(g);
    for (const t of [-1, 0, 1]) mesh(new THREE.SphereGeometry(0.1, 20, 14), orange, g, [t * 0.085, 0.015, 0.13 - abs(t) * 0.02], [0.62, 0.42, 1.5], [0, t * 0.28, 0]);
    return g;
  });

  const wear = { scarf: new THREE.Group(), crown: new THREE.Group(), explorer: new THREE.Group() };
  const wrap = (g) => { mesh(new THREE.TorusGeometry(0.42, 0.105, 20, 64), red, g, [0, 1.5, 0.02], [1.02, 0.96, 1], [PI / 2 + 0.06, 0, 0]); };
  wrap(wear.scarf); const tail = new THREE.Group(); tail.position.set(0.2, 1.46, 0.45); wear.scarf.add(tail);
  mesh(new THREE.SphereGeometry(0.1, 20, 14), red, tail); mesh(new THREE.CapsuleGeometry(0.085, 0.38, 8, 16), red, tail, [0.05, -0.27, 0.03], [1, 1, 0.42], [-0.12, 0, 0.16]);
  const stripe = fuzzy({ color: 0xfff1d8 }); for (const y of [-0.37, -0.45]) mesh(new THREE.CapsuleGeometry(0.087, 0.012, 6, 16), stripe, tail, [0.05 - y * 0.05, y, 0.045], [1, 0.22, 0.44], [-0.12, 0, 0.16]);
  torso.add(wear.scarf);
  const crown = wear.crown; crown.position.set(0.05, 0.845, 0.02); crown.rotation.set(0.1, 0, -0.12); mesh(new THREE.CylinderGeometry(0.25, 0.23, 0.13, 40, 1, true), gold, crown); gold.side = THREE.DoubleSide;
  for (let i = 0; i < 7; i += 1) { const a = (i / 7) * PI * 2; mesh(new THREE.ConeGeometry(0.062, 0.17, 12), gold, crown, [sin(a) * 0.24, 0.13, cos(a) * 0.24]); mesh(new THREE.SphereGeometry(0.03, 12, 10), i % 2 ? red : own(new THREE.MeshStandardMaterial({ color: 0x4bb7ff, roughness: 0.2 })), crown, [sin(a) * 0.245, 0, cos(a) * 0.245]); }
  head.add(crown);
  const ex = wear.explorer; ex.position.set(0, 0.68, 0); mesh(new THREE.TorusGeometry(0.44, 0.035, 12, 60), leather, ex, [0, 0.02, 0], [1.06, 1, 1], [PI / 2 - 0.22, 0, 0]);
  for (const s of [-1, 1]) { mesh(new THREE.TorusGeometry(0.105, 0.026, 14, 36), gold, ex, [s * 0.13, 0.11, 0.43], [1, 1, 1], [-0.45, s * 0.24, 0]); mesh(new THREE.SphereGeometry(0.1, 24, 16), own(new THREE.MeshPhysicalMaterial({ color: 0x79d2ff, roughness: 0.05, transparent: true, opacity: 0.75, clearcoat: 1 })), ex, [s * 0.13, 0.11, 0.425], [1, 1, 0.35], [-0.45, s * 0.24, 0]); }
  head.add(ex);

  // thought sparkles
  const sparks = Array.from({ length: 9 }, (_, i) => { const m = mesh(new THREE.OctahedronGeometry(0.035 + (i % 3) * 0.012), own(new THREE.MeshBasicMaterial({ color: [0x8fd0ff, 0xffd36b, 0xffffff][i % 3], transparent: true })), scene); m.castShadow = false; return m; });

  let state = "check", target = {}, level = 0, levelIn = 0, mic = 0, micIn = 0, raf = 0, last = 0, t = 0, born = 0, dead = false, visible = true;
  let blinkAt = 1.4, blink = 0, trick = null, trickAt = 6, look = [0, 0], looking = [0, 0], outfit = "scarf";
  const P = { lean: 0, tilt: 0, nod: 0, turn: 0, wing: 0.16, lift: 0, brow: 0, lid: 1, spark: 0, sway: 1, tuck: 0 };
  const POSE = {
    check: { lid: 0.82, sway: 0.7 }, listening: { lean: 0.1, tilt: 0.13, brow: 0.35, lid: 1.06, sway: 0.6 }, thinking: { nod: -0.2, turn: 0.3, tilt: -0.1, brow: -0.25, spark: 1, wing: 0.1, sway: 0.8 },
    speaking: { lean: 0.03, brow: 0.2, wing: 0.24 }, muted: { nod: 0.2, lid: 0.32, wing: 0.05, sway: 0.4, tuck: 1 },
  };
  const REST = { ...P };
  const setState = (s) => { if (!POSE[s]) return; if (s !== state && s === "thinking") trick = null; state = s; target = { ...REST, ...POSE[s] }; };
  const setOutfit = (o) => { outfit = OUTFITS.includes(o) ? o : "scarf"; for (const k of Object.keys(wear)) wear[k].visible = k === outfit; if (outfit === "explorer") wear.scarf.visible = true; };
  const TRICKS = { hop: 0.9, shiver: 0.8, peek: 1.8, flap: 1.1, wave: 1.7 };
  const play = (n) => { trick = { n, a: 0 }; };

  function frame(now) {
    raf = 0; if (dead || !visible || document.hidden) return;
    const dt = min(0.05, (now - last) / 1000 || 0.016); last = now; t += dt; born += dt;
    level += (levelIn - level) * (1 - exp(-dt * (levelIn > level ? 38 : 15))); mic += (micIn - mic) * (1 - exp(-dt * 12));
    for (const k of Object.keys(P)) P[k] += ((target[k] ?? REST[k]) - P[k]) * (1 - exp(-dt * 6));
    if (t > blinkAt) { blink = 1; blinkAt = t + 1.6 + Math.random() * 3.8 - (Math.random() < 0.18 ? 1.45 : 0); }
    blink = max(0, blink - dt * 7);
    if (!still && !trick && t > trickAt && (state === "check" || state === "listening") && mic < 0.12) { play(["hop", "shiver", "peek", "flap"][(Math.random() * 4) | 0]); trickAt = t + 7 + Math.random() * 9; }
    let hop = 0, shake = 0, flap = 0, peek = 0, wave = 0;
    if (trick) { trick.a += dt / TRICKS[trick.n]; const a = trick.a, e = sin(min(1, a) * PI); if (trick.n === "hop") hop = e; if (trick.n === "shiver") shake = e; if (trick.n === "flap") flap = e; if (trick.n === "peek") peek = sin(a * PI * 2); if (trick.n === "wave") wave = e; if (a >= 1) trick = null; }
    const m = still ? 0 : 1, breathe = sin(t * 1.9) * m, talk = state === "speaking" ? level : 0;
    looking[0] += (look[0] - looking[0]) * (1 - exp(-dt * 5)); looking[1] += (look[1] - looking[1]) * (1 - exp(-dt * 5));

    bird.position.y = hop * 0.2 + abs(sin(t * 7)) * talk * 0.03 * m;
    bird.rotation.set(P.lean + mic * 0.05, looking[0] * 0.18 + P.turn * 0.35, sin(t * 1.15) * 0.028 * P.sway * m + sin(t * 60) * 0.014 * shake);
    const squash = 1 + breathe * 0.011 - hop * 0.03 + talk * 0.018; torso.scale.set(2 - squash, squash, 2 - squash);
    head.position.y = 1.56 - P.tuck * 0.09 + breathe * 0.008; head.rotation.set(P.nod - P.lean * 0.6 - looking[1] * 0.16 + sin(t * 5.3) * talk * 0.1 * m + peek * 0.04, P.turn + looking[0] * 0.34 + peek * 0.55 + sin(t * 1.7) * talk * 0.18 * m, P.tilt * (1 + mic * 0.5) + sin(t * 0.8) * 0.02 * m + sin(t * 3.1) * talk * 0.07 * m);
    const open = 0.02 + min(1, level * 1.25) * 0.6; jaw.rotation.x = state === "muted" ? 0 : open * 0.55; jaw.position.set(0, -open * 0.085, open * 0.05); upper.rotation.x = -min(1, level) * 0.13;
    const lid = max(0.06, P.lid * (1 - blink * 0.96) * (1 - 0.18 * smooth(0.45, 0.9, talk)));
    for (const e of eyes) { e.ball.scale.set(0.92 + mic * 0.05, 1.12 * min(1.12, lid + mic * 0.1), 0.5); e.shine.visible = lid > 0.5; e.shine.position.set(looking[0] * 0.012 + P.turn * 0.03, looking[1] * 0.012 - P.nod * 0.03, 0); e.brow.position.y = 0.6 + P.brow * 0.035 + mic * 0.02 + talk * 0.02; e.brow.rotation.z = PI / 2 - e.s * (0.16 - P.brow * 0.42) ; }
    for (const w of wings) {
      const gesture = talk * (0.45 + 0.4 * sin(t * 3.7 + w.s * 1.3)) * m, first = w.s > 0 ? wave : 0;
      w.g.rotation.z = w.s * (P.wing + gesture + breathe * 0.02 + mic * 0.1 + abs(sin(t * 16)) * flap * 1.1 + hop * 0.7 + first * (2.05 + 0.28 * sin(t * 13)));
      w.g.rotation.x = -talk * 0.4 * (w.s > 0 ? 1 : 0.6) - (w.s > 0 ? P.spark * 0.0 : 0) + sin(t * 1.3 + w.s) * 0.03 * m;
    }
    feet.forEach((f, i) => { f.position.y = 0.03 + hop * 0.2 + (state === "speaking" ? max(0, sin(t * 6 + i * PI)) * talk * 0.03 * m : 0); });
    tail.rotation.set(sin(t * 2.1) * 0.06 * m - hop * 0.5, 0, sin(t * 1.4) * 0.05 * m + talk * 0.05);
    sparks.forEach((s, i) => { const a = (t * 0.42 + i / sparks.length) % 1, ang = i * 2.4 + t * 0.7; s.position.set(0.5 + sin(ang) * 0.3 * (0.4 + a), 2.1 + a * 0.72, 0.25 + cos(ang) * 0.25); s.rotation.set(t * 2, t * 1.6 + i, 0); s.material.opacity = P.spark * sin(a * PI) * 0.95; s.scale.setScalar(0.5 + P.spark * 0.7 * sin(a * PI)); s.visible = P.spark > 0.03; });
    glow.intensity = P.spark * 3 + mic * 5;
    renderer.render(scene, camera); raf = requestAnimationFrame(frame);
  }
  const wake = () => { if (!raf && !dead && visible && !document.hidden) { last = performance.now(); raf = requestAnimationFrame(frame); } };
  const size = () => { const w = host.clientWidth || 200, h = host.clientHeight || 200; renderer.setPixelRatio(min(2, window.devicePixelRatio || 1)); renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); };
  const point = (e) => { const r = host.getBoundingClientRect(); look = [max(-1, min(1, (e.clientX - r.left - r.width / 2) / (window.innerWidth / 2))), max(-1, min(1, -(e.clientY - r.top - r.height / 3) / (window.innerHeight / 2)))]; };
  const ro = new ResizeObserver(() => { size(); wake(); }); ro.observe(host);
  const io = new IntersectionObserver(([x]) => { visible = x.isIntersecting; wake(); }); io.observe(host);
  window.addEventListener("pointermove", point, { passive: true }); document.addEventListener("visibilitychange", wake);
  setOutfit(outfit); setState("check"); size(); if (!still) play("wave"); wake();
  return {
    setState, setOutfit, play, setLevel: (x) => { levelIn = min(1, max(0, x)); }, setMic: (x) => { micIn = min(1, max(0, x)); },
    destroy() { dead = true; cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); window.removeEventListener("pointermove", point); document.removeEventListener("visibilitychange", wake); trash.forEach((x) => x.dispose?.()); renderer.dispose(); renderer.forceContextLoss?.(); canvas.remove(); },
  };
}

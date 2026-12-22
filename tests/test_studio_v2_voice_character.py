"""The voice character effects: they do what the sliders say, and leave a natural voice alone."""
import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

MODULES = Path(__file__).resolve().parents[1] / "studio_v2" / "modules"

PROGRAM = r"""
import { readFileSync } from "node:fs";
const dir = process.env.MODULES;
const url = (s) => "data:text/javascript;base64," + Buffer.from(s).toString("base64");
const engineUrl = url(readFileSync(dir + "/voice_character.js", "utf8"));
const E = await import(engineUrl);
const R = await import(url(readFileSync(dir + "/voice_rack.js", "utf8").replace('"./voice_character.js"', JSON.stringify(engineUrl))));

// A made-up voice: 125 Hz buzz with two resonances, three "words" with silences between them.
const rate = 24000, x = new Float32Array(rate * 3);
let a1 = 0, a2 = 0, b1 = 0, b2 = 0, phase = 0;
for (let i = 0; i < x.length; i += 1) {
  const t = (i / rate) % 1, loud = t < 0.75 ? Math.sin((Math.PI * t) / 0.75) : 0;
  phase += 125 / rate; let p = 0; if (phase >= 1) { phase -= 1; p = 1; }
  const f = (h, bw, z1, z2) => { const r = Math.exp((-Math.PI * bw) / rate); return p + 2 * r * Math.cos((2 * Math.PI * h) / rate) * z1 - r * r * z2; };
  const u = f(600, 90, a1, a2); a2 = a1; a1 = u; const v = f(1500, 120, b1, b2); b2 = b1; b1 = v;
  x[i] = 0.02 * loud * (u + v);
}
const run = (p, piece = 3840, seed = 3) => {
  const c = new E.VoiceCharacter(); c.set({ ...E.NATURAL, ...p }); c.reset(seed);
  const out = [], events = [];
  for (let i = 0; i < x.length; i += piece) { out.push(...c.process(x.slice(i, i + piece))); events.push(...c.takeEvents()); }
  out.push(...c.flush()); events.push(...c.takeEvents());
  return { y: Float32Array.from(out), events };
};
const hz = (y) => { const s = y.slice(6000, 12000); let best = 0, at = 0; for (let L = 60; L < 300; L += 1) { let c = 0; for (let i = 0; i + L < s.length; i += 1) c += s[i] * s[i + L]; c /= s.length - L; if (c > best) { best = c; at = L; } } return rate / at; };
const rms = (y) => Math.sqrt(y.reduce((n, v) => n + v * v, 0) / y.length);
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const wild = { pitch: 3, size: 0.4, pacing: 1, life: 1, squawk: 1, beak: 0.6 };
const a = run(wild), b = run(wild, 1000), natural = run({});

const heard = [], due = [], perf = R.createVoicePerformer({ onAct: (k) => heard.push(k), wait: (f) => due.push(f), cancel: () => {} });
perf.setSettings(wild);
const live = []; for (let i = 0; i < x.length; i += 3840) live.push(...perf.process(x.slice(i, i + 3840), { sampleRate: rate, epoch: 2 }));
const busy = perf.busy(); live.push(...perf.finish().samples);
const again = perf.perform(perf.last()).flatMap((p) => [...p]);
perf.scheduled({ inMs: 0, samples: again.length, sampleRate: rate });
due.forEach((f) => f());

console.log(JSON.stringify({
  natural_untouched: same(natural.y, x), slicing_changes_nothing: same(a.y, b.y), finite: a.y.every(Number.isFinite), peak: Math.max(...a.y.map(Math.abs)),
  events: a.events.length, hz: hz(x), hz_up: hz(run({ pitch: 4 }).y), hz_size: hz(run({ size: 0.6 }).y), loud: rms(run({ pitch: 4, size: 0.4 }).y) / rms(x),
  length: a.y.length / x.length, plain_length: run({ beak: 0.5 }).y.length / x.length,
  presets_ok: Object.values(E.CHARACTER_PRESETS).every((p) => JSON.stringify(E.cleanCharacter(p)) === JSON.stringify({ ...E.NATURAL, ...p })),
  clean: E.cleanCharacter({ pitch: 99, size: "x", life: -3 }), replay_same: same(live, again), busy, idle: !perf.busy(), acts: heard,
}));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class VoiceCharacterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(
            ["node", "--input-type=module", "-e", PROGRAM], env={**os.environ, "MODULES": str(MODULES)}, capture_output=True, text=True, timeout=60
        )
        assert done.returncode == 0, done.stderr[-2000:]
        cls.r = json.loads(done.stdout)

    def test_natural_leaves_every_sample_alone(self):
        self.assertTrue(self.r["natural_untouched"])

    def test_how_the_sound_is_sliced_does_not_matter(self):
        self.assertTrue(self.r["slicing_changes_nothing"])
        self.assertTrue(self.r["finite"])
        self.assertLess(self.r["peak"], 1.0)

    def test_pitch_moves_pitch_and_size_does_not(self):
        self.assertAlmostEqual(self.r["hz_up"] / self.r["hz"], 2 ** (4 / 12), delta=0.04)
        self.assertAlmostEqual(self.r["hz_size"] / self.r["hz"], 1.0, delta=0.03)

    def test_loudness_and_length_stay_close(self):
        self.assertAlmostEqual(self.r["loud"], 1.0, delta=0.25)
        self.assertAlmostEqual(self.r["plain_length"], 1.0, delta=0.02)
        self.assertLess(self.r["length"], 1.6)

    def test_settings_are_kept_within_range(self):
        self.assertTrue(self.r["presets_ok"])
        self.assertEqual((self.r["clean"]["pitch"], self.r["clean"]["size"], self.r["clean"]["life"]), (8, 0, 0))

    def test_replay_repeats_the_performance_and_moves_the_bird(self):
        self.assertTrue(self.r["replay_same"])
        self.assertTrue(self.r["busy"] and self.r["idle"])
        self.assertGreater(self.r["events"], 0)
        self.assertTrue(self.r["acts"] and set(self.r["acts"]) <= {"hop", "flap", "shiver"})


if __name__ == "__main__":
    unittest.main()

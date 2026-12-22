"""Each character has his own opening lines, fitted to the moment and without quick repeats."""
import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "studio_v2" / "modules" / "voice_greetings.js"
PROGRAM = r"""
import { readFileSync } from "node:fs";
const G = await import("data:text/javascript;base64," + readFileSync(process.env.MODULE).toString("base64"));
const box = {}, store = { getItem: (k) => box[k] ?? null, setItem: (k, v) => { box[k] = v; } };
const at = (h, d = 1) => new Date(2030, 0, d, h, 0, 0), said = [];
for (let i = 0; i < 40; i += 1) said.push(G.pickGreeting("penguin", { now: at(14), store, random: () => ((i * 7) % 10) / 10 }));
const broken = { getItem() { throw new Error("no"); }, setItem() { throw new Error("no"); } };
console.log(JSON.stringify({
  repeats: said.some((l, i) => said.slice(Math.max(0, i - 4), i).includes(l)), kinds: new Set(said).size,
  overlap: G.GREETINGS.penguin.any.some((l) => G.GREETINGS.archmage.any.includes(l)),
  morning: G.greetingsFor("penguin", { now: at(8) }).includes(G.GREETINGS.penguin.morning[0]),
  noon_has_night: G.greetingsFor("penguin", { now: at(14) }).includes(G.GREETINGS.penguin.night[0]),
  away: G.greetingsFor("archmage", { now: at(14, 9), lastSeen: at(14, 1).getTime() }).includes(G.GREETINGS.archmage.away[0]),
  first_time_back: G.greetingsFor("penguin", { now: at(14) }).includes(G.GREETINGS.penguin.back[0]),
  private_window: typeof G.pickGreeting("archmage", { store: broken }), unknown: G.greetingsFor("nobody", { now: at(14) }).length,
  longest: Math.max(...Object.values(G.GREETINGS).flatMap((g) => Object.values(g).flat()).map((l) => l.length)),
}));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class VoiceGreetingTests(unittest.TestCase):
    def test_greetings(self):
        done = subprocess.run(["node", "--input-type=module", "-e", PROGRAM], env={**os.environ, "MODULE": str(MODULE)}, capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr[-500:])
        r = json.loads(done.stdout)
        self.assertFalse(r["repeats"] or r["overlap"] or r["noon_has_night"] or r["first_time_back"])
        self.assertTrue(r["morning"] and r["away"] and r["unknown"])
        self.assertGreater(r["kinds"], 4)
        self.assertEqual(r["private_window"], "string")
        self.assertLess(r["longest"], 80)


if __name__ == "__main__":
    unittest.main()

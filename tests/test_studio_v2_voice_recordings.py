"""The chat bubble of a spoken turn: what he heard, escaped, and the pieces of the Examine panel."""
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
const utils = url("export const escapeHtml = (v) => String(v ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\"/g,'&quot;');");
const R = await import(url(readFileSync(dir + "/voice_recordings.js", "utf8").replace('"./utils.js"', JSON.stringify(utils))));

const msg = { session_id: "s1", turn_id: 3, recording: { key: "k", seconds: 2.1 } };
const pending = R.makeVoiceTurn(msg);
const before = R.renderVoiceBubbleHtml(pending, 0);
R.settleHeard(pending, true, "<img src=x onerror=alert(1)>");
const after = R.renderVoiceBubbleHtml(pending, 0);
const failed = R.makeVoiceTurn(msg);
R.settleHeard(failed, false, "");

// The words arrive on the voice socket.
const socket = new EventTarget(); socket.readyState = 1;
const sent = [];
const connect = ({ onJson }) => {
  const side = { readyState: 1, close() {}, send: (t) => { const m = JSON.parse(t); sent.push(m); onJson({ type: "decode_result", request_id: m.request_id, ok: true, text: "asked again" }); } };
  setTimeout(() => onJson({ type: "session_ready" }), 0);
  return side;
};
let drawn = 0;
const recordings = R.createVoiceRecordings({ connect, render: () => { drawn += 1; }, voiceSocket: () => socket });
const live = R.makeVoiceTurn(msg);
const left = R.makeVoiceTurn({ ...msg, turn_id: 4 });
recordings.follow(live);
recordings.follow(left);
socket.dispatchEvent(Object.assign(new Event("message"), { data: JSON.stringify({ type: "heard_text", session_id: "s1", turn_id: 3, ok: true, text: "open the editor" }) }));
socket.dispatchEvent(new Event("close"));  // left voice mode before the second one arrived
await new Promise((r) => setTimeout(r, 20));

const slots = [
  { idx: 0, heard: true, slot_type: "boundary", label: "<audio_start>", neighbors: [] },
  { idx: 1, heard: false, slot_type: "speech", neighbors: [{ token: "no", cosine: 0.9 }] },
  { idx: 9, heard: true, slot_type: "speech", time_s: 0, loudness_dbfs: -12, neighbors: [{ token: " <b>", cosine: 0.4 }] },
  { idx: 10, heard: true, slot_type: "speech", time_s: 0.5, loudness_dbfs: -20, neighbors: [{ token: " there", cosine: 0.3 }] },
];
console.log(JSON.stringify({
  before, after, failed: failed.content, live: live.content, left: left.content, sent, drawn,
  none: R.renderVoiceBubbleHtml(R.makeVoiceTurn({ session_id: "s1", turn_id: 5 }), 1),
  joined: R.joinNearestTokens(slots), table: R.renderSlotTableHtml(slots),
  facts: R.renderFactsHtml({ facts: { num_tokens: 40, hash: "<x>" }, xray_ms: 90, same_as_heard: true }),
}));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class VoiceRecordingPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = subprocess.run(
            ["node", "--input-type=module", "-e", PROGRAM], env={**os.environ, "MODULES": str(MODULES)},
            capture_output=True, text=True, timeout=60,
        )
        assert run.returncode == 0, run.stderr
        cls.out = json.loads(run.stdout)

    def test_bubble_waits_then_shows_escaped_words(self):
        self.assertIn("Spoken message…", self.out["before"])
        self.assertIn("data-voice-examine", self.out["before"])
        self.assertIn("&lt;img", self.out["after"])
        self.assertNotIn("<img", self.out["after"])
        self.assertIn("What he heard", self.out["after"])
        self.assertEqual(self.out["failed"], "Spoken, 2.1 s (could not write it down)")
        self.assertNotIn("data-voice-examine", self.out["none"])

    def test_words_come_from_the_voice_socket_or_are_asked_for_again(self):
        self.assertEqual(self.out["live"], "open the editor")
        self.assertEqual(self.out["left"], "asked again")
        self.assertEqual([(m["turn_id"], m["mode"], m["key"]) for m in self.out["sent"]], [(4, "verbatim", "k")])
        self.assertEqual(self.out["drawn"], 2)

    def test_examine_pieces(self):
        self.assertEqual(self.out["joined"], "<b> there")
        self.assertNotIn("<b>", self.out["table"])
        self.assertIn("not given to him", self.out["table"])
        self.assertNotIn("<x>", self.out["facts"])


if __name__ == "__main__":
    unittest.main()

import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import screen as s

# Use the public synthetic reader fixture with the same Ref class as the gate.
_prior = Path(__file__).resolve().parents[1] / "economics" / "test_economics.py"
with patch.dict(sys.modules, economics=s.economics):
    replay_fixture = runpy.run_path(str(_prior))["fixture"]


def receipt(scope, **data):
    return dict(epoch=2, scope=scope, status="complete", **data)


def fixture():
    c, d, manifest = replay_fixture()
    parity = receipt("CD", C=c, D=d, manifest=manifest, checks=dict.fromkeys(s.PARITY, True))
    plan = dict(epoch=2, first="BD", tokens=65536, versions=dict.fromkeys(s.SUITES, 3),
                replay_digest=s.economics.capture.digest(parity))
    suites = {k: receipt(k, baseline=3, candidate=3, no_regression=True) for k in s.SUITES}
    pairs = []
    for i in range(5):
        scope = str(i + 1)
        pair = receipt(scope, matched=True, order="DB" if i % 2 else "BD", reviewed=False)
        for arm in "BD":
            pair[arm] = receipt(scope + arm, seconds=900, tokens=65536, round_cap=None,
                                cutoffs=0, fallbacks=0, elapsed_ms=100 if arm == "B" else 110,
                                verified=True, world=dict.fromkeys(s.WORLD, True))
        pairs.append(pair)
    return plan, dict(suites=suites, safety=receipt("safety", **dict.fromkeys(s.SAFETY, True)),
                      parity=parity, pairs=pairs)


def fail(pair, arm):
    pair[arm]["verified"] = False
    pair[arm]["world"]["after_load"] = False
    pair["reviewed"] = pair["B"]["verified"] and not pair["D"]["verified"]


class Screen(unittest.TestCase):
    def test_boundary(self):
        plan, data = fixture()
        pairs = data["pairs"]
        fail(pairs[4], "B")
        fail(pairs[4], "D")
        result = s.screen(plan, data)
        self.assertTrue(result["ready"])
        self.assertEqual(result["common"], 4)
        for pair in pairs[:2]:
            pair["D"]["elapsed_ms"] += 1
        result = s.screen(plan, data)
        self.assertFalse(result["ready"])
        self.assertEqual(result["median_ms"]["D"], 110.5)

    def test_counts(self):
        plan, data = fixture()
        pairs = data["pairs"]
        fail(pairs[0], "D")
        self.assertIn("behind pi", s.screen(plan, data)["reasons"])
        fail(pairs[1], "B")
        pairs[1]["D"]["elapsed_ms"] = 800000
        self.assertEqual(s.screen(plan, data)["common"], 3)
        self.assertTrue(s.screen(plan, data)["ready"])
        pairs[0]["reviewed"] = False
        self.assertFalse(s.screen(plan, data)["ready"])
        pairs[0]["reviewed"] = True
        fail(pairs[2], "D")
        fail(pairs[2], "B")
        self.assertIn("below four", s.screen(plan, data)["reasons"])

    def test_missing_skipped_stale(self):
        plan, data = fixture()
        for row in [data["safety"], data["parity"], *data["suites"].values(),
                    data["pairs"][0], data["pairs"][0]["B"]]:
            with patch.dict(row, epoch=1):
                self.assertFalse(s.screen(plan, data)["ready"])
            with patch.dict(row, status="skipped"):
                self.assertFalse(s.screen(plan, data)["ready"])
        for suite, row in data["suites"].items():
            for change in [dict(candidate=4), dict(candidate=4, baseline=4),
                           dict(no_regression=False)]:
                with patch.dict(row, change):
                    self.assertFalse(s.screen(plan, data)["ready"])
            with patch.dict(data["suites"]):
                del data["suites"][suite]
                self.assertFalse(s.screen(plan, data)["ready"])

    def test_controls(self):
        plan, data = fixture()
        pair = data["pairs"][0]
        for row, keys in [(data["safety"], s.SAFETY), (pair["D"]["world"], s.WORLD),
                          (data["parity"]["checks"], s.PARITY)]:
            for key in keys:
                with patch.dict(row, {key: False}):
                    self.assertFalse(s.screen(plan, data)["ready"])
                with patch.dict(row):
                    del row[key]
                    self.assertFalse(s.screen(plan, data)["ready"])
        for key, value in dict(seconds=901, tokens=65535, round_cap=64, cutoffs=1,
                               fallbacks=1, elapsed_ms=True, verified=1).items():
            with patch.dict(pair["D"], {key: value}):
                self.assertFalse(s.screen(plan, data)["ready"])

    def test_no_overlap(self):
        plan, data = fixture()
        for pair in data["pairs"]:
            fail(pair, "B")
        result = s.screen(plan, data)
        self.assertFalse(result["ready"])
        self.assertIn("no common success", result["reasons"])
        self.assertIsNone(result["median_ms"]["D"])

    def test_replay(self):
        plan, data = fixture()
        parity = data["parity"]
        with patch.dict(parity["C"], model="other"), patch.dict(parity["D"], model="other"):
            self.assertFalse(s.screen(plan, data)["ready"])
        parity["C"]["requests"][0]["fresh"] = None
        plan["replay_digest"] = s.economics.capture.digest(parity)
        self.assertFalse(s.screen(plan, data)["ready"])

    def test_pair_binding(self):
        plan, data = fixture()
        pairs = data["pairs"]
        for change in [dict(order="DB"), dict(matched=False), dict(D=pairs[1]["D"])]:
            with patch.dict(pairs[0], change):
                self.assertFalse(s.screen(plan, data)["ready"])
        pairs.pop()
        self.assertFalse(s.screen(plan, data)["ready"])
        pairs.append(pairs[0])
        self.assertFalse(s.screen(plan, data)["ready"])

    def test_history(self):
        path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
        if "REPLAY_LEDGER" not in os.environ and not path.exists():
            self.skipTest("optional historical ledger absent")
        reader = s.economics.reader
        history = json.loads(path.read_text(), object_pairs_hook=reader.transport._unique)
        self.assertEqual(reader.replay(history)["deferred_logical"], 18435)
        for arm in ("pi", "kvdeck"):
            self.assertIs(history[arm]["verified"], False)
        plan, data = fixture()
        data["pairs"] = [dict(B=history["pi"], D=history["kvdeck"])]
        self.assertFalse(s.screen(plan, data)["ready"])
        self.assertFalse(s.screen(plan, history)["ready"])

"""Synthetic tests of the score arithmetic. No model results."""
import dataclasses
import math
import unittest
from score_pairs import LABELS, Probe, score_pair


def row(width, scores):
    return Probe(width, "shared_target", "frozen_model", dict(zip(LABELS, scores)))


def histories():
    return [(row(w, old), row(w, (-8, -8, -1)), row(w, (-8, -8, -1)))
            for w, old in [(16, (-1, -8, -8)), (32, (-8, -1, -8))]]


class PairScoringTests(unittest.TestCase):
    def test_converged(self):
        result = score_pair(*histories(), margin_floor=0.01)
        self.assertEqual(result["candidate_conditional_tv"], 0)
        self.assertEqual(result["fresh_conditional_tv"], 0)
        for key in ("from_16", "from_32"):
            self.assertEqual(result[key]["recovery"], 1)
            self.assertTrue(result[key]["current_beats_both"])

    def test_each_reader_keeps_its_old_answer(self):
        stale = [(o, f, o) for o, f, _ in histories()]
        result = score_pair(*stale, margin_floor=0.01)
        self.assertGreater(result["candidate_conditional_tv"], .99)
        self.assertEqual(result["from_16"]["recovery"], 0)
        self.assertEqual(result["from_32"]["recovery"], 0)

    def test_equal_and_wrong_is_detectable(self):
        same = [(o, f, row(o.old_width, (-1, -8, -8))) for o, f, _ in histories()]
        result = score_pair(*same, margin_floor=.01)
        self.assertEqual(result["candidate_conditional_tv"], 0)
        self.assertFalse(result["from_32"]["current_beats_both"])

    def test_near_tie_and_extreme_scores(self):
        left, right = histories()
        x = row(16, (-10000, -20000, -10000.001))
        result = score_pair((x, left[1], x), right, margin_floor=.01)
        self.assertIsNone(result["from_16"]["recovery"])
        self.assertTrue(math.isfinite(result["from_16"]["log_candidate_set_mass"]))

    def test_weak_reference_and_unclamped_overshoot(self):
        left, right = histories()
        weak = row(16, (-8, -1, -3))
        better = row(32, (-15, -15, -1))
        result = score_pair((left[0], weak, left[2]), (*right[:2], better), margin_floor=.01)
        self.assertIsNone(result["from_16"]["recovery"])
        self.assertGreater(result["from_32"]["recovery"], 1.0)

    def test_reject_mixed_or_missing_scores(self):
        left, right = histories()
        for bad in [dict(config="different"), dict(target="different"), dict(old_width=16),
                    dict(log_scores={}), dict(log_scores={k: 0 for k in LABELS}), dict(log_scores={k: -math.inf for k in LABELS})]:
            with self.assertRaises(ValueError):
                score_pair(left, (*right[:2], dataclasses.replace(right[2], **bad)), margin_floor=0)

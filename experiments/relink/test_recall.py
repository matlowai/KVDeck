"""Reproduce first and second decision checks using only reduced synthetic rows."""
import copy
import json
from pathlib import Path
import unittest

from score_recall import PAIRS, philox_word, summarize


class RecallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(__file__).with_name('recall.json').read_bytes())

    def test_counter_and_slot(self):
        for pair, expected in zip(PAIRS[:3], (596100021, 2158708657, 3441685955), strict=True):
            self.assertEqual(philox_word(pair[0], 0, 152), expected)
            self.assertEqual(philox_word(pair[1], 140, 152), expected)
            self.assertNotEqual(philox_word(pair[1], 141, 152), expected)
        fresh, resumed = PAIRS[-1]
        self.assertEqual(philox_word(fresh, 0, 143), philox_word(resumed, 140, 143))
        self.assertNotEqual(philox_word(fresh, 0, 152), philox_word(resumed, 140, 152))

    def test_stopped_attempt_is_separate(self):
        counts = summarize(self.data, 'recall01')['counts']
        self.assertEqual(counts['rows'], 161)
        self.assertEqual(counts['late'], 1)
        self.assertEqual(counts['excluded_sets'], 1)

    def test_completed_panel(self):
        stats = summarize(self.data, 'recall02')
        self.assertEqual(stats['counts']['rows'], 246)
        self.assertEqual(stats['counts']['recall_predicted'], 246)
        self.assertEqual(stats['counts']['identical_controls'], 50)
        self.assertEqual(stats['triplets'], dict(complete=48, same_scores=48, low_high_flips=15))
        self.assertEqual([stats['fixed'][q]['wrong'] for q in range(3)], [1, 2, 15])
        self.assertEqual(stats['fixed'][2]['wrong_when_top'], 10)
        self.assertEqual(stats['fixed'][2]['wrong_when_tied'], 3)
        self.assertEqual(stats['changes']['n'], 24)
        self.assertEqual(stats['changes']['joint'], 10)

    def test_overlapping_rows_rejected(self):
        data = copy.deepcopy(self.data)
        data['recall02'].append(data['recall02'][0])
        with self.assertRaises(AssertionError):
            summarize(data, 'recall02')

    def test_missing_score_rejected(self):
        data = copy.deepcopy(self.data)
        data['recall02'][0][-1].pop()
        with self.assertRaises(AssertionError):
            summarize(data, 'recall02')

    def test_each_contrast_has_a_declared_marker(self):
        cases = self.data['cases']
        for case in cases:
            self.assertIn(case['marker'], case['alphabet'])
            self.assertEqual(len(set(case['alphabet'])), 10)
            self.assertEqual(case['answers'][-1], 3)
        self.assertEqual([c['answers'] for c in cases[6:]], [[6, 5, 3, 3]] * 4)

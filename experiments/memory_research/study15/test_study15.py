import unittest
from itertools import combinations_with_replacement
from unittest.mock import patch
from pathlib import Path

import study15 as study


def receipt(shared):
    return dict(frozen_176_once=True, independent_join=True, same_history=True,
                parsed_6000=[shared, 2-shared, 3-shared, 22+shared])


class Audit(unittest.TestCase):
    def test_published_arithmetic(self):
        result = study.audit()
        self.assertEqual(result["verdict"], "falsified")
        self.assertEqual(result["saved"], 342902)
        self.assertEqual(result["retained"], 958188)
        self.assertEqual(round(result["uniform"]), 1059974)

    def test_exact_boundary(self):
        groups = [(*row[:3], top) for row, top in
                  zip(study.TOP, (50000, 220000, 500000, 345804))]
        self.assertEqual(study.audit(groups)["verdict"], "arithmetic possibility")
        groups[-1] = (22, 6, 414249, 345803)
        self.assertEqual(study.audit(groups)["verdict"], "falsified")

    def test_bad_margins(self):
        for row in [(30, 3, 59412, 8934), (31, 3, 59413, 8934),
                    (31, 3, 59412, 300), (31, 3, 59412, 59413)]:
            with self.assertRaises(ValueError):
                study.audit((row,) + study.TOP[1:])

    def test_floor(self):
        for values in combinations_with_replacement(range(6), 5):
            for k in range(1, 5):
                summary = (5, k, sum(values), sum(values[-k:]))
                for omitted in range(6):
                    self.assertLessEqual(study.retained_floor(summary, omitted),
                                         sum(values[:5-omitted]))

    def test_survivor(self):
        rules = list(study.policies())
        self.assertEqual(len(rules), 15)
        survivors = [r for r in rules if r["needed"] <= r["available_at_most"]]
        self.assertEqual(survivors, [dict(budgets=["6000"], retries=27,
                                          floor=47500, needed=2, available_at_most=2)])

    def test_overlap(self):
        self.assertEqual(study.score(receipt(0))["verdict"], "oracle affordable")
        for common in (1, 2):
            self.assertEqual(study.score(receipt(common))["verdict"], "falsified")

    def test_unverified(self):
        for changes in [dict(independent_join=1), dict(parsed_6000=[0, 2, 3, 21]),
                        dict(parsed_6000=[1, 2, 2, 22])]:
            with self.assertRaises(ValueError):
                study.score(receipt(0) | changes)
        with patch.object(Path, "read_text", return_value='{"x":1,"x":2}'):
            self.assertEqual(study.from_ledger(), dict(verdict="open"))

import unittest
from fractions import Fraction

from study11 import blind, persistence, select, structural


def fixture():
    return dict(same_frozen_equal_pairs=True, independent_blind_scoring=True,
                same_base_and_suite=True, base_fails_reference_passes=True,
                complete_isolated_runs=True,
                outcomes=[[7, 0, 0, 0], [0, 3, 0, 0],
                          [1, 0, 0, 0], [0, 0, 0, 15]])


class Study(unittest.TestCase):
    def test_reversal(self):
        rows = [(1, 1, 0)]*7 + [(1, 0, 1)]*5 + [(1, 0, 0)]*24
        result = persistence(rows, (0, 0), (20, 3), 2)
        self.assertTrue(result["persists"])
        self.assertEqual(result["paired"], Fraction(2, 36))
        self.assertEqual(result["equal"], result["paired"])
        self.assertEqual(result["omitted"], 22)
        self.assertEqual(result["full"], Fraction(-1, 58))
        self.assertGreater(result["own"], 0)

    def test_tie_and_loss(self):
        for extra in (0, 1):
            rows = [(1, 1, 1)]*7 + [(1, 0, extra)] + [(1, 0, 0)]*28
            self.assertFalse(persistence(rows, (0, 0), (20, 1-extra), 2)["persists"])

    def test_incomplete_or_pooled(self):
        rows = [(1, 1, 1)]*7 + [(1, 0, 0)]*27
        for tail in ([(2, 0, 0)], [(1, 0, 0)], [(1, 0, 0)]*2):
            with self.assertRaises(ValueError):
                persistence(rows+tail, (0, 0), (20, 0), 2)

    def test_switch_scope(self):
        a, b = {"file": b"a\n"}, {"file": b"b\n"}
        self.assertEqual(select({}, a, b), "text")
        self.assertEqual(select({}, {}, b), "mounted")
        self.assertEqual(select({}, a, {}), "mounted")
        self.assertEqual(select({}, a, None), "text")
        self.assertEqual(select({}, None, b), "mounted")
        self.assertIsNone(select({}, None, None))

    def test_structural_loss(self):
        groups = dict(smaller=[2, 0, 0, 18], equal=[6, 2, 1, 10],
                      larger=[3, 0, 0, 27], text_only=[0, 1, 0, 1],
                      mounted_only=[0, 0, 7, 35], neither=[0, 0, 0, 8])
        self.assertEqual(structural(groups), dict(baseline=20, selected=21,
                         gains=2, losses=1, switches=19, supported=False))
        groups["neither"][-1] -= 1
        with self.assertRaises(ValueError):
            structural(groups)

    def test_hidden_loss(self):
        data = fixture()
        self.assertTrue(blind(data)["supported"])
        data["outcomes"][3] = [0, 0, 1, 14]
        self.assertEqual(blind(data), dict(gains=3, losses=1, hidden_losses=1,
                                           supported=False))

    def test_blind_controls(self):
        for key in fixture().keys() - {"outcomes"}:
            with self.assertRaises(ValueError):
                blind(dict(fixture(), **{key: False}))
        for row in ([0, 0, 0, 14], [True, 0, 0, 14], [-1, 0, 0, 16]):
            data = fixture()
            data["outcomes"][3] = row
            with self.assertRaises(ValueError):
                blind(data)
        data = fixture()
        data["outcomes"][1] = [3, 0, 0, 0]
        self.assertFalse(blind(data)["supported"])

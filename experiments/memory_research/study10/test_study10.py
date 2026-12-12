import unittest
from study10 import audit, classify, sensitivity, size
from fractions import Fraction


def fixture():
    return dict(independently_verified=True, same_frozen_pairs_and_candidates=True,
                used_classify_before_scoring=True, sole_and_null_unchanged=True,
                groups=dict(smaller=[1, 1, 0, 1], equal=[10, 0, 2, 10],
                            larger=[0, 1, 4, 39], text_only=[0, 1, 0, 1],
                            mounted_only=[0, 0, 2, 40], neither=[0, 0, 0, 8]))


class Study(unittest.TestCase):
    def test_lines(self):
        base = {"a": b"a\nb\n"}
        replacement = {"a": b"a\nc\n"}
        deletion = {"a": b"a\n"}
        self.assertEqual(size(base, replacement), 2)
        self.assertEqual(size(base, {"b": base["a"]}), 4)
        self.assertEqual(classify(base, deletion, replacement), ("smaller", "text"))
        self.assertEqual(classify(base, replacement, deletion), ("larger", "mounted"))
        self.assertEqual(classify(base, deletion, {"a": b"b\n"}), ("equal", "mounted"))

    def test_missing(self):
        self.assertEqual(classify({}, {}, None), ("text_only", "text"))
        self.assertEqual(classify({}, None, {}), ("mounted_only", "mounted"))
        self.assertEqual(classify({}, None, None), ("neither", None))

    def test_gain(self):
        self.assertEqual(audit(fixture()), dict(pairs=121, switches=3, gains=1,
                         losses=0, baseline=20, selected=21, supported=True))

    def test_loss_even_with_net_gain(self):
        data = fixture()
        data["groups"].update(smaller=[1, 2, 1, 1], larger=[0, 0, 3, 39])
        self.assertFalse(audit(data)["supported"])

    def test_no_gain(self):
        data = fixture()
        data["groups"].update(smaller=[1, 0, 0, 1], larger=[0, 2, 4, 39])
        self.assertFalse(audit(data)["supported"])

    def test_invalid(self):
        for change in [dict(equal=[10, 0, 2, 9]), dict(smaller=[True, 1, 0, 1]),
                       dict(text_only=[0, 0, 1, 1], larger=[0, 2, 3, 39]),
                       dict(equal=[10, 1, 2, 9])]:
            data = fixture()
            data["groups"].update(change)
            with self.assertRaises(ValueError):
                audit(data)
        with self.assertRaises(ValueError):
            audit(dict(fixture(), sole_and_null_unchanged=False))

    def test_reversal(self):
        self.assertEqual(sensitivity(6, (2, 1), (6, 2)),
                         (Fraction(-1, 6), Fraction(1, 6), Fraction(1, 4)))
        self.assertEqual(sensitivity(6, (0, 0), (6, 2))[1:], (None, None))
        self.assertIsNone(sensitivity(6, (3, 1), (4, 2))[2])
        with self.assertRaises(ValueError):
            sensitivity(6, (3, 4), (4, 2))

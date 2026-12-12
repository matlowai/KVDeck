"""Verify that invalid controls cannot silently become successful transfers."""
from copy import deepcopy
import unittest

from verify import digest, read, validate


class FrozenControlTests(unittest.TestCase):
    def setUp(self):
        self.case, = read("pilot.json")["cases"]
        self.condition = self.case["rows"][4]
        self.row = read("drain.json")["rows"][4]

    def test_accepts_verified_revision(self):
        self.assertEqual(validate(self.case, self.row, self.condition, strict=True), (True, True))

    def test_rejects_corrupt_observations(self):
        for key, value in [
            ("completion", 191), ("engine", 191), ("generated_at_swap", 189),
            ("cursor", 257), ("forced_sha256", "changed"), ("answer", 25),
            ("finish", "length"), ("logp", [0, -1, float("nan")]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(self.case, dict(self.row, **{key: value}), self.condition, strict=True)

    def test_obsolete_value_and_recall_are_separate(self):
        case = read("transfer.json")["cases"][0]
        condition = next(c for c in case["rows"] if c[0] == "early_change_a")
        count = len(case["tape"]) + len(case["middle"]) + 2
        row = dict(deepcopy(self.row), name=condition[0], forced_sha256=digest(case["tape"]),
                   middle_sha256=digest(case["middle"]), emitted=count,
                   engine=count+1, completion=count+1, answer=15+6, recall=15+5)
        self.assertEqual(validate(case, row, condition, strict=True), (False, True))
        self.assertEqual(validate(case, dict(row, answer=18, recall=23), condition,
                                  strict=True), (True, False))

import unittest

from study01 import compare


def fixture(split):
    builds = [("anchor", 0)]
    if split:
        builds.append(("stable", 100))
    cost = 300 if split else 449
    phases = builds + [("source0", cost), ("D00", 30), ("D01", 16),
                       ("C00", 0 if split else 500), ("C01", 0),
                       ("C10", 0 if split else 466), ("source1", cost), ("D10", 30)]
    rows = []
    for name, fresh in phases:
        row = dict(phase=name, fresh=fresh, cached=500-fresh, logical=500,
                   generated=1, wall_s=0.01)
        if name.startswith(("C", "D")):
            row.update(correct=True, stop="stop", generated=5)
        rows.append(row)
    return dict(case="split_sequence" if split else "sequence", rows=rows,
                balanced=True, released=True, order="DC", Cutoffs=0, chats=6,
                exact=6, MeanGen=5, MaxGen=5)


class Audit(unittest.TestCase):
    def check(self, split):
        return compare(fixture(False), split, matched=True)

    def test_drift(self):
        result = self.check(fixture(True))
        self.assertTrue(result["prediction"])
        self.assertEqual(result["drift"], dict(C=-966, D=-198))
        self.assertEqual(result["excess_delta"], 768)
        self.assertEqual(result["split"]["generated"]["D"], 19)
        self.assertEqual(result["split"]["wall_ms"]["D"], 70)

    def test_original_failure(self):
        data = fixture(True)
        data["rows"][3]["correct"] = False
        data["exact"] -= 1
        result = self.check(data)
        self.assertTrue(result["bounds"])
        self.assertFalse(result["prediction"])
        self.assertEqual(result["split"]["misses"], ["D00"])

    def test_strict_bounds(self):
        for index, value in [(-2, 449), (1, 298)]:
            data = fixture(True)
            data["rows"][index].update(fresh=value, cached=500-value)
            self.assertFalse(self.check(data)["prediction"])

    def test_rebuild_or_missing_call(self):
        for rebuild in (True, False):
            data = fixture(True)
            if rebuild:
                data["rows"].insert(-2, data["rows"][1])
            else:
                data["rows"].pop(4)
            with self.assertRaises(ValueError):
                self.check(data)

    def test_receipts(self):
        for key, value in [("balanced", False), ("released", None), ("Cutoffs", 1),
                           ("order", "CD"), ("exact", 4)]:
            data = fixture(True)
            data[key] = value
            with self.assertRaises(ValueError):
                self.check(data)
        data = fixture(True)
        data["rows"][1]["cached"] += 1
        with self.assertRaises(ValueError):
            self.check(data)

    def test_unmatched_or_absent(self):
        for matched in (False, None):
            with self.assertRaises(ValueError):
                compare(fixture(False), fixture(True), matched=matched)
        with self.assertRaises(ValueError):
            self.check({**fixture(True), "rows": []})

import json
import unittest
from unittest.mock import patch

import study14 as s


def fixture():
    # Invented allocations constrained to the published totals.
    return dict(frozen_pairs_once=True, independent_margins=True, same_history=True,
                margins={"6000": [30, 10, 26, 2, 3, 60000, 13000],
                         "16000": [60, 35, 54, 6, 10, 260000, 24000],
                         "48000": [49, 33, 48, 6, 7, 539784, 21000],
                         "full": [22, 12, 22, 4, 6, 414249, 9142]},
                joined={"6000": [1, 1, 2, 26, 60000, 0],
                        "16000": [5, 1, 5, 49, 260000, 0],
                        "48000": [5, 1, 2, 41, 539784, 0],
                        "full": [3, 1, 3, 15, 218817, 195432]})


class Audit(unittest.TestCase):
    def test_boundary(self):
        data = fixture()
        self.assertEqual(s.score(data)["verdict"], "fixed-history feasible")
        data["joined"]["full"][-2:] = [218816, 195433]
        self.assertEqual(s.score(data)["verdict"], "falsified")

    def test_other_budget(self):
        data = fixture()
        data["joined"]["6000"][-2:] = [59999, 1]
        self.assertEqual(s.score(data)["verdict"], "falsified")

    def test_swap_preserves_global_totals(self):
        data = fixture()
        data["joined"]["6000"][4] += 1
        data["joined"]["16000"][4] -= 1
        with self.assertRaises(ValueError):
            s.score(data)

    def test_same_arm_counts_wrong_overlap(self):
        data = fixture()
        data["joined"]["full"][:4] = [4, 0, 2, 16]
        with self.assertRaises(ValueError):
            s.score(data)

    def test_open(self):
        data = fixture()
        data["independent_margins"] = False
        for raw in ('{}', '{"a":1,"a":2}', json.dumps(data)):
            with patch.object(s.Path, "read_text", return_value=raw):
                self.assertEqual(s.from_ledger()["verdict"], "open")

    def test_peak(self):
        result = s.latest()
        self.assertEqual(result["minimum_peak"], 56603)
        self.assertEqual(result["floor_one_below"], 185297)
        self.assertEqual(result["floor_at_peak"], 185283)
        self.assertEqual(result["budget"], 185286)
        self.assertAlmostEqual(float(s.uniform(s.LATEST)), 1059973.655, places=3)

from itertools import product
import unittest
from unittest.mock import patch

import study36 as s


class Verification(unittest.TestCase):
    def test_original_misses_and_covered_outcomes(self):
        for good, source, exact, probes, request in s.prior.pairs(True, True):
            baseline = s.prior.publish(source, 1, request, probes)
            self.assertEqual(baseline == exact, good)
            for label in ("original", "held_out"):
                args = source, 1, request, probes[0].name, s.POOLS[label]
                self.assertEqual(s.verify(*args, False).published, baseline)
                result = s.verify(*args)
                self.assertEqual(result.status, "publish" if good else "reject")
                self.assertEqual(result.published, exact if good else None)

    def test_lower_tie(self):
        data = b"jobs=last|routes=last"
        pool = (s.LOW, s.ALL, s.TAIL)
        self.assertEqual(s.select(data, "jobs", pool), (1, 4))
        self.assertEqual(s.winner(data, "jobs", s.LOW[0]), 2)
        self.assertEqual(s.winner(data, "jobs", s.ALL[0]), 2)
        self.assertEqual(s.winner(b"jobs=first|routes=last", "jobs", s.ALL[0]), 0)

    def test_three_candidate_reference(self):
        for scores in product(range(3), repeat=3):
            for policy, sign in (("first", -1), ("last", 1)):
                data = ("routes=last|jobs=" + policy).encode()
                expected = max(range(3), key=lambda i: (scores[i], sign * i))
                self.assertEqual(s.winner(data, "jobs", scores), expected)

    def test_missing_either_caller(self):
        partial = s.POOLS["partial"]
        for pools in (partial, partial[::-1], s.POOLS["absent"], ((), ())):
            for _, source, _, probes, request in s.prior.pairs(True, True):
                result = s.verify(source, 1, request, probes[0].name, pools)
                self.assertEqual(result.status, "unresolved")
                self.assertIsNone(result.published)

    def test_independent_expectations(self):
        _, source, _, probes, request = next(s.prior.pairs(True, True))
        for broken in ((((2, 2), 1, 1), s.PAIR), (s.PAIR, ((2, 2), 0, 0))):
            pools = tuple((entry,) for entry in broken)
            result = s.verify(source, 1, request, probes[0].name, pools)
            self.assertEqual(result.status, "reject")

    def test_accounting(self):
        with patch.object(s, "winner", wraps=s.winner) as counted:
            rows = s.experiment()
        total = 0
        for label, cost in zip(("original", "held_out", "absent", "partial"),
                               (64, 80, 64, 48)):
            row = rows[label]
            self.assertEqual(row["first"]["selection"], 0)
            self.assertEqual(row["adaptive"]["selection"], cost)
            for arm in row.values():
                self.assertEqual(arm["staged"], 16)
                total += arm["staged"] + arm["selection"]
            self.assertEqual(row["first"].get("bad_wrong", 0),
                             0 if label == "partial" else 4)
        self.assertEqual(total, counted.call_count)

    def test_stale_parent(self):
        _, source, _, probes, request = next(s.prior.pairs(True, True))
        with self.assertRaisesRegex(ValueError, "revision mismatch"):
            s.verify(source, 0, request, probes[0].name, s.POOLS["original"])


if __name__ == "__main__":
    unittest.main()

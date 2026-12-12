import unittest

import study35 as s


class Publication(unittest.TestCase):
    def test_paired_counts(self):
        common = dict(agreement_exact=4, agreement_wrong=4, requested_exact=4,
                      both_exact=4)
        self.assertEqual(s.experiment(), {
            "visible": dict(common, requested_stop=4, both_stop=4),
            "masked": dict(common, requested_wrong=4, both_stop=4),
            "stress": dict(common, requested_wrong=4, both_wrong=4),
        })

    def test_neighbor(self):
        source = s.Source(1, b"jobs=last|routes=last")
        probes = (s.Probe("jobs", (3, 2), 0), s.Probe("routes", (2, 2), 1))
        wrong = s.address.Target(1, 0), s.Edit(17, 21, b"last", b"first")
        result = s.publish(source, 1, wrong, probes, "requested")
        self.assertEqual(result, s.Source(2, b"jobs=last|routes=first"))
        self.assertEqual(s.choose(result.data, "routes", (2, 2)), 0)
        with self.assertRaisesRegex(ValueError, "caller mismatch"):
            s.publish(source, 1, wrong, probes)
        self.assertEqual(source, s.Source(1, b"jobs=last|routes=last"))

    def test_each_pair(self):
        for masked in (True, False):
            for good, source, exact, probes, request in s.pairs(masked):
                for p in probes:
                    self.assertEqual(s.choose(exact.data, p.name, p.scores), p.expected)
                candidate = s.publish(source, 1, request, probes, "agreement")
                self.assertEqual(candidate == exact, good)
                if good:
                    self.assertEqual(s.publish(source, 1, request, probes), exact)
                else:
                    with self.assertRaisesRegex(ValueError, "caller mismatch"):
                        s.publish(source, 1, request, probes)

    def test_stale_and_disagreeing(self):
        _, source, _, probes, request = next(s.pairs(False))
        with self.assertRaisesRegex(ValueError, "revision mismatch"):
            s.publish(source, 0, request, probes)
        conflict = s.address.Target(1, 0), request[1]
        with self.assertRaisesRegex(ValueError, "addresses disagree"):
            s.publish(source, 1, conflict, probes)

    def test_blind_spot(self):
        for good, source, exact, probes, request in s.pairs(True, True):
            if not good:
                leaked = s.publish(source, 1, request, probes)
                self.assertNotEqual(leaked, exact)
                self.assertEqual(s.choose(leaked.data, probes[0].name, (2, 2)), 1)
                self.assertEqual(s.choose(exact.data, probes[0].name, (2, 2)), 0)

    def test_duplicate_caller(self):
        _, source, _, probes, request = next(s.pairs(True))
        with self.assertRaisesRegex(ValueError, "invalid check"):
            s.publish(source, 1, request, probes[:1] * 2)


if __name__ == "__main__":
    unittest.main()

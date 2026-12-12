import unittest

import study37 as study


class Verification(unittest.TestCase):
    def trials(self, label):
        for kind, source, wanted, batch, exact in study.cases():
            staged = study.writer.address.guarded(source, 1, batch)
            self.assertEqual(staged == exact, kind == "correct")
            self.assertEqual(staged == source, kind == "unchanged")
            checks = study.observe(source, staged, wanted, study.POOLS[label])
            yield kind, staged, checks, exact

    def test_partial(self):
        for label, hidden in (("partial", "both"), ("mirror", "unchanged")):
            for kind, staged, checks, exact in self.trials(label):
                self.assertEqual(checks.covered, (label == "partial", label == "mirror"))
                self.assertEqual(study.decide(staged, checks, False), ("unresolved", None))
                expected = "unresolved" if kind in (hidden, "correct") else "reject"
                self.assertEqual(study.decide(staged, checks, True), (expected, None))

    def test_full(self):
        for label in ("original", "held_out"):
            for kind, staged, checks, exact in self.trials(label):
                self.assertEqual(checks.covered, (True, True))
                expected = ("publish", exact) if kind == "correct" else ("reject", None)
                for mode in (False, True):
                    self.assertEqual(study.decide(staged, checks, mode), expected)

    def test_no_signal(self):
        for kind, staged, checks, exact in self.trials("absent"):
            self.assertEqual(checks.covered, (False, False))
            self.assertEqual(checks.matches, (True, True))
            for mode in (False, True):
                self.assertEqual(study.decide(staged, checks, mode), ("unresolved", None))

    def test_previous_control(self):
        for kind, source, wanted, batch, exact in study.cases():
            if len(batch) != 1:
                continue
            staged = study.writer.address.guarded(source, 1, batch)
            for pools in study.POOLS.values():
                old = study.selection.verify(source, 1, batch[0], wanted, pools)
                checks = study.observe(source, staged, wanted, pools)
                self.assertEqual(study.decide(staged, checks, False), old[:2])
                self.assertEqual((checks.selection_calls, len(checks.matches)), old[2:])

    def test_work_and_reduction(self):
        report = study.experiment()
        for label, cost in zip(("original", "held_out", "absent", "partial", "mirror"),
                               (128, 160, 128, 96, 96)):
            row = report[label]
            self.assertEqual((row["selection"], row["staged"]), (cost, 32))
            if label in ("partial", "mirror"):
                self.assertLess(row["mismatch_wrong_unresolved"],
                                row["coverage_wrong_unresolved"])

    def test_stale_and_missing(self):
        _, source, wanted, batch, exact = next(study.cases())
        with self.assertRaises(ValueError):
            study.writer.address.guarded(source, 0, batch)
        with self.assertRaises(ValueError):
            study.observe(source, exact, wanted, (study.POOLS["partial"][0], ()))


if __name__ == "__main__":
    unittest.main()

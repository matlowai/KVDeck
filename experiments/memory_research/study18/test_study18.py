import unittest
from collections import Counter

import study18 as model


class Recovery(unittest.TestCase):
    def setUp(self):
        self.start = next(model.parents())
        self.request = ("a", 0, "double")
        self.meter = Counter()
        self.events = list(model.submit(self.start, self.request, self.meter))
        self.saved = self.events[-2][1]

    def test_lost_reply(self):
        self.assertIsNone(self.events[-2][2])
        self.assertEqual(self.events[-1][1], self.saved)
        for _ in range(2):
            self.assertEqual(model.finish(self.saved, self.request, self.meter),
                             (self.saved, (1, 2)))
        self.assertEqual(self.meter["built_states"], 5)
        self.assertEqual(self.meter["hits"], 2)

    def test_before_commit(self):
        for _, root, reply in self.events[:-2]:
            self.assertIsNone(reply)
            self.assertFalse(root.records)
            recovered, result = model.finish(root, self.request, Counter())
            self.assertEqual(result, (1, 2))
            self.assertEqual(model.read(recovered.image), model.expected(2, 1))

    def test_delayed(self):
        later, result = model.finish(self.saved, ("b", 1, "double"), self.meter)
        self.assertEqual(result, (2, 4))
        self.assertEqual(model.finish(later, self.request, self.meter), (later, (1, 2)))
        with self.assertRaisesRegex(ValueError, "stale parent"):
            model.finish(later._replace(records=later.records[1:]), self.request, Counter())

    def test_conflicts_and_stale(self):
        for request in (("a", 1, "double"), ("a", 0, "halve")):
            with self.assertRaises(model.Conflict):
                model.finish(self.saved, request, self.meter)
        with self.assertRaisesRegex(ValueError, "stale parent"):
            model.finish(self.saved, ("b", 0, "double"), self.meter)
        self.assertEqual(model.read(self.saved.image), model.expected(2, 1))

    def test_corrupt_neighbor_on_hit(self):
        image = self.saved.image
        bad = model.read(image)._replace(neighbor=b"changed")
        broken = image._replace(slots=image.slots[:-1] + (bad,))
        with self.assertRaisesRegex(ValueError, "mixed slot"):
            model.finish(self.saved._replace(image=broken), self.request, self.meter)

    def test_accounting(self):
        totals = model.experiment()
        for group, count, committed in (("main", 130, 52), ("partial", 478, 0)):
            row = totals[group]
            self.assertEqual(row["cuts"], count)
            self.assertEqual(row["built_states"], 5 * (3 * count - committed))
            self.assertEqual(row["retry_states"], 5 * (count - committed))
            self.assertEqual(row["probes"], 8 * count + committed)
            self.assertEqual(row["fixed_rejections"], count + committed)
            self.assertEqual(row["blind_extra_effects"], count + committed)
            self.assertEqual(row["conflicts"], 2 * count)
            self.assertEqual(row["lost_after_eviction"], count)
            self.assertEqual(row["hits"], 2 * count + committed)


if __name__ == "__main__":
    unittest.main()

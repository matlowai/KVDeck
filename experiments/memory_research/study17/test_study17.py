import unittest

from study17 import Image, canonical, double, experiment, partial_cuts, publish, reopen


class Recovery(unittest.TestCase):
    def setUp(self):
        self.base = canonical(b"rate=1;end")
        self.store = Image(0, (self.base,))
        self.events = list(publish(self.store, 0, 6, b"", b"2"))

    def test_orphan_is_invisible(self):
        for _, image, _ in self.events[:3]:
            self.assertEqual(reopen(image), self.base)
            final = list(double(image, 0))[-1][1]
            self.assertEqual(reopen(final), canonical(b"rate=2;end", 1))
            self.assertEqual(final.head, 2)
        for _, image, _ in self.events[:2]:
            with self.assertRaises(ValueError):
                reopen(image._replace(head=1))

    def test_root_before_ack(self):
        root = self.events[-2][1]
        self.assertEqual(root, self.events[-1][1])
        self.assertEqual(reopen(root), canonical(b"rate=12;end", 1))
        with self.assertRaisesRegex(ValueError, "stale"):
            list(double(root, 0))
        self.assertEqual(reopen(list(double(root, 1))[-1][1]),
                         canonical(b"rate=24;end", 2))

    def test_leading_zero(self):
        current = canonical(b"rate=01;end", 1)
        self.assertEqual(current.caller[1], self.base.caller[1])
        for bad in (current._replace(caller=self.base.caller),
                    current._replace(states=self.base.states),
                    current._replace(states=current.states[:5] + self.base.states[5:6]
                                     + current.states[6:]),
                    current._replace(neighbor=b"changed")):
            with self.assertRaisesRegex(ValueError, "mixed"):
                reopen(Image(0, (bad,)))

    def test_revert(self):
        changed = self.events[-1][1]
        back = list(publish(changed, 1, 6, b"2", b""))[-1][1]
        self.assertEqual(reopen(back), self.base._replace(revision=2))
        with self.assertRaises(ValueError):
            list(double(back, 0))

    def test_noop(self):
        self.assertEqual(list(publish(self.store, 0, 5, b"1", b"1")),
                         [("ack", self.store, 0)])

    def test_retry(self):
        pending = list(double(self.store, 0))[-2][1]
        self.assertEqual(reopen(pending).source, b"rate=2;end")
        with self.assertRaises(ValueError):
            list(double(pending, 0))
        repeated = list(double(pending, 1))[-1][1]
        self.assertEqual(reopen(repeated).source, b"rate=4;end")

    def test_partial_publication(self):
        self.assertEqual(partial_cuts(), {"partial bytes": 48, "partial states": 45,
                                          "staged": 465, "dependent": 465})

    def test_partial_prefixes(self):
        events = list(publish(self.store, 0, 6, b"", b"2", granular=True))
        target = canonical(b"rate=12;end", 1)
        for phase, field in (("partial bytes", "source"), ("partial states", "states")):
            parts = [getattr(image.slots[-1], field)
                     for name, image, _ in events if name == phase]
            full = getattr(target, field)
            self.assertEqual(parts, [full[:i] for i in range(1, len(full))])

    def test_matrix(self):
        self.assertEqual(experiment(), dict(cuts=26, mixed_rejected=5,
                         masked=1, first=125, abandoned=75, second=130,
                         full=510, blind_retry_errors=26))


if __name__ == "__main__":
    unittest.main()

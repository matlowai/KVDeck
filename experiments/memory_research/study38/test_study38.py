import unittest

import study38 as s


class Verification(unittest.TestCase):
    def test_partial(self):
        hidden = []
        for label, kind, exact, result in s.trials():
            if label not in ("partial", "mirror"):
                continue
            staged, checks, before, after, size = result
            self.assertEqual(checks.covered, (label == "partial", label == "mirror"))
            if staged != exact and before == ("unresolved", None):
                hidden.append((label, kind))
                self.assertEqual(after, ("reject", None))
            else:
                self.assertEqual(before, after)
        self.assertCountEqual(hidden, [("partial", "both"), ("mirror", "unchanged")] * 4)

    def test_all_decisions(self):
        total = 0
        for label, kind, exact, result in s.trials():
            staged, checks, before, after, size = result
            self.assertEqual(staged == exact, kind == "correct")
            expected = ("reject", None)
            if staged == exact:
                expected = (("publish", exact) if all(checks.covered)
                            else ("unresolved", None))
            self.assertEqual(after, expected)
            if label in ("original", "held_out"):
                self.assertTrue(all(checks.covered))
                self.assertEqual(before, after)
            elif label == "absent":
                self.assertEqual(before, ("unresolved", None))
            total += size
        self.assertEqual(total, 3440)

    def test_shift(self):
        count = 0
        for kind, parent, wanted, batch, exact in s.prior.cases():
            if kind == "correct" and parent.data.startswith(wanted.encode()):
                count += 1
                contract = s.bind(parent, wanted)
                self.assertEqual(exact.data.index(b"|"), parent.data.index(b"|") + 1)
                self.assertTrue(s.permits(contract, exact))
                self.assertFalse(s.permits(contract, exact._replace(
                    data=exact.data.replace(b"last", b"first"))))
        self.assertEqual(count, 2)

    def test_parent(self):
        _, parent, wanted, batch, exact = next(s.prior.cases())
        contract = s.bind(parent, wanted)
        for stale in (parent._replace(revision=2), parent._replace(data=exact.data)):
            with self.assertRaises(ValueError):
                s.compare(contract, stale, batch, s.prior.POOLS["original"])
        self.assertFalse(s.permits(contract, exact._replace(revision=3)))

    def test_ambiguous_names(self):
        for data in (b"jobs=first|jobs=last", b"jobs=first|other=last",
                     b"jobs=first|routes=last|jobs=last"):
            with self.assertRaises(ValueError):
                s.fields(data)

    def test_order_limit(self):
        _, parent, wanted, _, exact = next(s.prior.cases())
        swapped = (b"routes=last", b"jobs=first")
        batch = [(s.writer.address.Target(i, 0),
                  s.writer.Edit(parent.data.index(old), parent.data.index(old) + len(old),
                                old, swapped[i]))
                 for i, old in enumerate(parent.data.split(b"|"))]
        result = s.compare(s.bind(parent, wanted), parent, batch, s.prior.POOLS["original"])
        staged, _, before, after, _ = result
        self.assertNotEqual(staged, exact)
        self.assertEqual(s.fields(staged.data), s.fields(exact.data))
        self.assertEqual(before, ("publish", staged))
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()

import unittest

import study22 as s


class Replay(unittest.TestCase):
    def test_restoration(self):
        self.assertEqual(s.replay("TR", "generation"), ("conflict", 10, 256))
        self.assertEqual(s.replay("TR", "value"), ("applied", 11, 512))

    def test_neighbor(self):
        self.assertEqual(s.replay("NN", "generation"), ("applied", 11, 512))
        self.assertEqual(s.replay("NN", "fixed"), ("conflict", 10, 256))

    def test_mixed_orders(self):
        for path in ("NT", "TN"):
            for arm in s.arms:
                self.assertEqual(s.replay(path, arm), ("conflict", 10, 512))

    def test_missing_updates(self):
        seen = []

        def broken(root, request, arm):
            after, answer = s.omit_updates(root, request, arm)
            if request.client and request.seq >= 5:
                seen.append((s.value(after.data), after.generation))
            return after, answer

        with self.assertRaisesRegex(AssertionError, "wrong decision"):
            s.replay("TR", "generation", broken)
        self.assertEqual(seen, [(512, 8), (256, 8)])
        self.assertEqual(s.experiment()["missing_updates"], "wrong decision")

    def test_no_change(self):
        root = s.initial()
        request = s.Intent(0, 1, "R", 0, 1, 0)
        after, answer = s.issue(root, request, "generation")
        self.assertEqual(answer, ("applied", 0, 1))
        self.assertEqual(after[:2], root[:2])
        self.assertNotEqual(after.receipts, root.receipts)

    def test_changed_retry(self):
        request = s.Intent(0, 1, "conditional", 0, 1, 0)
        after, _ = s.issue(s.initial(), request, "generation")
        with self.assertRaisesRegex(ValueError, "changed intent"):
            s.issue(after, request._replace(generation=1), "generation")

    def test_duplicate_effect(self):
        def duplicate(root, request, arm):
            after, reply = s.issue(root, request, arm)
            if request.action == "conditional" and after == root and reply != "retired":
                after, _ = s.issue(root, request._replace(seq=6, action="T"), arm)
            return after, reply

        for path in s.paths:
            with self.assertRaisesRegex(AssertionError, "retained retry"):
                s.replay(path, "generation", duplicate)

    def test_data_corruption(self):
        for field, bad in (("neighbor", 0), ("caller", ())):
            def corrupt(root, request, arm):
                after, reply = s.issue(root, request, arm)
                if request.action == "conditional":
                    data = after.data._replace(**{field: bad})
                    after = after._replace(data=data)
                return after, reply

            for path in ("NN", "NT"):
                with self.assertRaisesRegex(AssertionError, "conditional data"):
                    s.replay(path, "generation", corrupt)


if __name__ == "__main__":
    unittest.main()

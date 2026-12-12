import unittest
from unittest.mock import patch

import study34 as s


class Address(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(s.experiment(), dict(
            correct_baseline_correct=12, correct_guarded_correct=12,
            equal_baseline_correct=4, equal_guarded_correct=4,
            divergent_baseline_silent=5, divergent_baseline_refused=3,
            divergent_guarded_refused=8))

    def test_wrong_copy(self):
        source = s.prior.Source(1, "é|tt".encode())
        edit = s.prior.Edit(3, 4, b"t", b"!")
        target = s.Target(1, 1)
        self.assertEqual(s.prior.apply(source, 1, [edit]).data, "é|!t".encode())
        with self.assertRaises(ValueError):
            s.guarded(source, 1, [(target, edit)])
        correct = edit._replace(start=4, end=5)
        self.assertEqual(s.guarded(source, 1, [(target, correct)]).data,
                         "é|t!".encode())

    def test_all_divergences_stop_before_writer(self):
        with patch.object(s.prior, "apply") as writer:
            for kind, source, target, edit, _ in s.fixtures():
                if kind == "divergent":
                    before = tuple(source)
                    with self.assertRaisesRegex(ValueError, "addresses disagree"):
                        s.guarded(source, 1, [(target, edit)])
                    self.assertEqual(tuple(source), before)
            writer.assert_not_called()

    def test_field_and_occurrence(self):
        source = s.prior.Source(1, b"x|tt|tt")
        edit = s.prior.Edit(5, 6, b"t", b"!")
        for target in (s.Target(1, 0), s.Target(2, 1), s.Target(-1, 0),
                       s.Target(2, 2), s.Target(3, 0), s.Target(2, -1)):
            with self.subTest(target=target), self.assertRaises(ValueError):
                s.guarded(source, 1, [(target, edit)])
        self.assertEqual(s.resolve(b"x|aaa", s.Target(1, 1), b"aa"), (3, 5))

    def test_pinned_batch(self):
        source = s.prior.Source(1, b"x|tt")
        first = (s.Target(0, 0), s.prior.Edit(0, 1, b"x", b"long"))
        last = (s.Target(1, 1), s.prior.Edit(3, 4, b"t", b"!"))
        for batch in ([first, last], [last, first]):
            self.assertEqual(s.guarded(source, 1, batch).data, b"long|t!")
        for revision, batch in ((0, [first]), (1, [last, last]),
                                (1, [first, (s.Target(1, 0), last[1])])):
            with self.assertRaises(ValueError):
                s.guarded(source, revision, batch)
        self.assertEqual(source, (1, b"x|tt"))

    def test_shared_mistake_escapes(self):
        source = s.prior.Source(1, "é|tt".encode())
        wrong = (s.Target(1, 0), s.prior.Edit(3, 4, b"t", b"!"))
        self.assertEqual(s.guarded(source, 1, [wrong]).data, "é|!t".encode())


if __name__ == "__main__":
    unittest.main()

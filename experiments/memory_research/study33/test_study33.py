import unittest
from itertools import product

import study33 as s


class Batch(unittest.TestCase):
    def test_gate(self):
        self.assertEqual(s.experiment(), dict(
            pinned_correct=32, pinned_reader_errors=0, sequential_correct=16,
            sequential_reader_errors=8, sequential_refused=8,
            sequential_silent=8, rejected=7, mutations=0))

    def test_orders(self):
        for args in product(('t', 'é', 'e\u0301', '🌱'), (False, True),
                            (False, True), (False, True)):
            with self.subTest(args=args):
                source, edits, values = s.fixture(*args)
                expected = s.Source(2, s.oracle(source.data, edits))
                self.assertEqual(s.reader(expected), values)
                self.assertEqual(s.apply(source, 1, edits), expected)
                if args[3]:
                    self.assertEqual(s.apply(source, 1, edits, sequential=True),
                                     expected)
                elif args[2]:
                    wrong = s.apply(source, 1, edits, sequential=True)
                    self.assertNotEqual(wrong.data, expected.data)
                    self.assertEqual(s.reader(wrong)[1], args[0])
                    self.assertEqual(s.reader(wrong)[2 if args[1] else 3], '!')
                else:
                    with self.assertRaises(ValueError):
                        s.apply(source, 1, edits, sequential=True)

    def test_shift(self):
        source, edits, _ = s.fixture('t', True, True, False)
        self.assertEqual(source.data, b'a|t|t|t')
        self.assertEqual(s.apply(source, 1, edits, sequential=True).data,
                         b'axx|!|t|t')
        self.assertEqual(s.apply(source, 1, edits).data, b'axx|t|!|t')

    def test_atomic(self):
        for source, revision, edits in s.invalid():
            for order in (edits, edits[::-1]):
                with self.assertRaises(ValueError):
                    s.apply(source, revision, order)
                self.assertEqual(source, s.Source(1, 'ab|é'.encode()))

    def test_adjacent_and_stale(self):
        original = s.Source(0, b'ab')
        edits = (s.Edit(0, 1, b'a', b''), s.Edit(1, 2, b'b', b'ab'))
        self.assertEqual(s.apply(original, 0, edits), original)
        changed = s.apply(original, 0, edits[:1])
        self.assertEqual(changed, s.Source(1, b'b'))
        with self.assertRaises(ValueError):
            s.apply(changed, 0, [s.Edit(0, 1, b'b', b'x')])

    def test_types(self):
        source = s.Source(1, b'a')
        with self.assertRaises(ValueError):
            s.apply(source, 1, [s.Edit(False, 1, b'a', b'x')])
        with self.assertRaises(ValueError):
            s.apply(source, True, [])

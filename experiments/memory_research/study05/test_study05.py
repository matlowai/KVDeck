import itertools
import unittest

from study05 import audit, measure, rejected_floor


class Boundary(unittest.TestCase):
    def test_grid(self):
        unique = gains = 0
        for letters in itertools.product(b"ab", repeat=4):
            source = bytes(letters)
            for term in itertools.product(b"ab", repeat=2):
                search = bytes(term)
                before, full, after, check = measure(
                    source, source, [(0, 0, 2), (2, 2, 2)], search, True)
                self.assertEqual((after, check), (full, full))
                if full == 1:
                    unique += 1
                    gains += before == 0
                    self.assertEqual(before == 0, source[1:3] == search)
        self.assertEqual((unique, gains), (30, 10))

    def test_false_joins(self):
        spans = [(0, 0, 1), (1, 1, 1)]
        for source, render, layout in [
            (b"aabb", b"ab", [(0, 0, 1), (3, 1, 1)]),
            (b"ab", b"aabb", [(0, 0, 1), (1, 3, 1)]),
            (b"bab", b"ab", [(1, 0, 1), (0, 1, 1)])]:
            self.assertEqual(measure(source, render, layout, b"ab", True), (0, 1, 0, 0))
        self.assertEqual(measure(b"ab", b"ab", spans, b"ab", False), (None,) * 4)
        with self.assertRaises(ValueError):
            measure(b"ab", b"ac", spans, b"ab", True)

    def test_bytes_and_repeats(self):
        term = "éx".encode()
        spans = [(i % 3, i, 1) for i in range(6)]
        self.assertEqual(measure(term, term * 2, spans, term, True), (0, 1, 1, 1))
        self.assertEqual(measure(b"aaa", b"aaa", spans[:3], b"aa", True), (0, 2, 2, 2))

    def test_roster(self):
        hit = (False, True, False, True, 0, 1, 1, 1)
        stale = (False, True, False, False) + (None,) * 4
        bad = (False, False, False, True) + (None,) * 4
        rows = {1: (hit, stale), 2: (bad, hit[:5] + (2, 2, 2)),
                3: ((True,) + hit[1:3] + (True, 1, 1, 1, 1), hit)}
        frozen = {k: [c[:6] for c in p] for k, p in rows.items()}
        result = audit(frozen, rows)
        self.assertEqual(result["pairs"], {1: ("boundary", "stale"),
                         2: ("undecodable", "ambiguous"), 3: ("applied", "boundary")})
        self.assertEqual((result["boundary"], result["rejected"]), (2, 5))
        for changed in [(True,) + hit[1:], hit[:-1] + (0,), hit[:6] + (2, 2),
                        hit[:4] + (1,) + hit[5:]]:
            with self.assertRaises(ValueError):
                audit(frozen, rows | {1: (changed, stale)})
        with self.assertRaises(ValueError):
            audit(frozen, {1: rows[1]})

    def test_floor(self):
        for n in range(1, 5):
            for applied in range(n + 1):
                minima = {}
                for values in itertools.product(range(4), repeat=n):
                    key = sum(values), max(values)
                    minima[key] = min(minima.get(key, 100), sum(values[applied:]))
                for key, minimum in minima.items():
                    self.assertEqual(rejected_floor(n, applied, *key), minimum)
        with self.assertRaises(ValueError):
            rejected_floor(2, 1, 7, 3)

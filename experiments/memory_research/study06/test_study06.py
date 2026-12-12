import unittest
from itertools import product

from study06 import audit, overlap, stage


class Verification(unittest.TestCase):
    def setUp(self):
        self.base = {"a": [[False, 4], [True, 7]], "b": [[True, 1], [False, 4]]}
        self.rows = {
            "a": [[False, 4, [True, True, 1, 1, True], "later"],
                  [True, 7, None, "applied"]],
            "b": [[True, 1, None, "applied"],
                  [False, 4, [False, None, None, None, None], "format"]]}
        self.totals = {"text": [5, 1, 4], "mounted": [11, 1, 4]}

    def check(self):
        return audit(self.base, self.rows, self.totals)

    def test_half(self):
        result = self.check()
        self.assertIs(result["meets_half"], True)
        self.assertEqual(result["rejected"], 8)
        self.assertEqual(result["pairs"]["a"]["text"], ("later", 4))
        self.base["b"][1][1] = self.rows["b"][1][1] = 5
        self.totals["mounted"] = [12, 1, 5]
        self.assertIs(self.check()["meets_half"], False)

    def test_first_failure(self):
        for prefix, expected in [
                ([True, False], "stale"), ([True, True, 2], "source"),
                ([True, True, 0], "source"), ([True, True, 1, 0], "visibility"),
                ([True, True, 1, 1, False], "resolution")]:
            self.assertEqual(stage(prefix + [None]*(5-len(prefix))), expected)
        with self.assertRaises(ValueError):
            stage([True, False, 1, 1, True])

    def test_missing(self):
        self.rows["a"][0][2:] = [[True, True, 1, None, None], "unknown"]
        self.assertIsNone(self.check()["meets_half"])
        self.assertEqual(self.check()["generation"]["text"]["unknown"], 4)

    def test_disagreement(self):
        self.rows["a"][0][3] = "format"
        self.assertRaises(ValueError, self.check)

    def test_drift(self):
        for totals in ([6, 1, 4], [5, 0, 4], [5, 1, 3]):
            self.totals["text"] = totals
            self.assertRaises(ValueError, self.check)
        self.totals["text"] = [5, 1, 4]
        self.base["a"][0][0] = True
        self.assertRaises(ValueError, self.check)
        del self.rows["a"]
        self.assertRaises(ValueError, self.check)

    def test_exchange(self):
        self.assertEqual(overlap((1, 0, 1, 0), (0, 0, 1, 1)),
                         ((0, 1), (0, 1)))
        self.assertRaises(ValueError, overlap, (0, 1, 1, 0), (1, 0, 0, 1))

    def test_exhaustive(self):
        # Each arm fails, parses only, or matches. Enumerate three pairs.
        observed = {}
        for calls in product(range(3), repeat=6):
            pairs = list(zip(calls[::2], calls[1::2]))
            def table(level):
                bins = [2*(x < level)+(y < level) for x, y in pairs]
                return tuple(bins.count(i) for i in range(4))
            observed.setdefault((table(1), table(2)), []).append(
                (pairs.count((0, 2)), pairs.count((1, 1))))
        for tables, outcomes in observed.items():
            self.assertEqual(overlap(*tables),
                             tuple((min(v), max(v)) for v in zip(*outcomes)))

    def test_visible_rejection(self):
        from study06 import previous
        score = previous["prior"]["prior"]["score"]
        body = '{"search":"ab","replace":"ab"}'
        strict = score(body, "aabb", "same", "same", "aabb")["strict"]
        _, full, visible, checked = previous["measure"](
            b"aabb", b"aabb", [(0, 0, 2), (2, 2, 2)], b"ab", True)
        self.assertEqual((strict, checked), ("unchanged", 1))
        self.rows["a"][0][2] = [True, True, full, visible, True]
        self.assertEqual(self.check()["later"], 4)

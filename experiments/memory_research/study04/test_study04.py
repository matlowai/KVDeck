import itertools
import json
import unittest
from collections import Counter

from study04 import audit, classify, hits, prior, probe


def fence(search):
    return "```json\n" + json.dumps(dict(search=search, replace="z")) + "\n```"


class Coverage(unittest.TestCase):
    def test_gap(self):
        counts = Counter()
        for letters in itertools.product("ab", repeat=6):
            source = "".join(letters[:4])
            search = "".join(letters[4:])
            selected, full = hits(source, [(0, 1), (3, 4)], search)
            self.assertEqual(selected, 0)
            self.assertEqual(full, sum(source[i:i+2] == search for i in range(3)))
            if full == 1:
                counts[source[0] + source[3] == search] += 1
        self.assertEqual(counts, {True: 10, False: 20})

    def test_overlap(self):
        self.assertEqual(hits("aaa", [(0, 2), (0, 2)], "aa"), (1, 2))
        self.assertEqual(hits("aaa", [(0, 3), (1, 3)], "aa"), (2, 2))
        for bad in (None, [(-1, 2)], [(1, 4)], [(True, 2)]):
            with self.assertRaises(ValueError):
                hits("aaa", bad, "aa")

    def test_frozen_contrast(self):
        body = fence("x")
        old = prior["score"](body, "x", "new", "new", "z")
        self.assertEqual(old, dict(strict="format", diagnostic="reference"))
        for windows, result in (([], "omitted"), ([(0, 1)], "visible")):
            self.assertEqual(classify(*probe(body, "x", windows, True)), result)

    def test_controls(self):
        for body, current, expected in (
                (fence("x"), False, "stale"), (fence("x"), True, "ambiguous"),
                (fence("y"), True, "absent"), (fence("x")+"!", True, "undecodable"),
                ('{"search":"a","search":"x","replace":"z"}', True, "undecodable")):
            self.assertEqual(classify(*probe(body, "xx", [(0, 1)], current)), expected)

    def test_pairs(self):
        raw = probe(fence("x")[8:-4], "xy", [(1, 2)], True)
        wrapped = probe(fence("x"), "xy", [(1, 2)], True)
        applied = probe(fence("y")[8:-4], "xy", [(1, 2)], True)
        frozen = {"one": [False, True], "two": [False, False]}
        rows = {"two": [(False, *wrapped), (False, *raw)],
                "one": [(False, *raw), (True, *applied)]}
        result = audit(frozen, rows)
        self.assertEqual(result["rejected"], 3)
        self.assertEqual(result["omitted"], 3)
        self.assertEqual(result["breakdown"]["text", "wrapper", "omitted"], 1)
        self.assertEqual(result["pairs"]["one"], ("omitted", "applied"))

    def test_same_margins(self):
        # Synthetic witnesses for the two extremes allowed by the checkpoint.
        frozen = dict(enumerate([(True, True)] + [(False, False)] * 3 + [(False, True)]))
        for search, expected in (("x", 7), ("w", 0)):
            rows = {}
            for slot, pair in frozen.items():
                rows[slot] = [(ok, *probe(fence("y")[8:-4] if ok else fence(search),
                                          "xy", [(1, 2)], True)) for ok in pair]
            result = audit(frozen, rows)
            self.assertEqual(result["rejected"], 7)
            self.assertEqual(result["omitted"], expected)

    def test_block(self):
        valid = (False, True, False, True, 0, 1)
        frozen = {"one": [False, False]}
        for bad in ((True, *valid[1:]), valid[:-1], (*valid[:4], None, 1),
                    (*valid[:4], 2, 1), (*valid[:4], False, 1)):
            with self.assertRaises(ValueError):
                audit(frozen, {"one": [valid, bad]})
        with self.assertRaises(ValueError):
            audit(frozen, {})

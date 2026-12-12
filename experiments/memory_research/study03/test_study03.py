import itertools
import json
import unittest

from study03 import bounds, score


def example(old="x = 1", new="x = 2", source="x = 1", selected="current"):
    body = json.dumps(dict(search=old, replace=new))
    return score("```json\n" + body + "\n```", source, selected, "current", "x = 2")


class Repair(unittest.TestCase):
    def test_bounds(self):
        for n in range(1, 6):
            vectors = list(itertools.product((0, 1), repeat=n))
            possible = {}
            for a, b in itertools.product(vectors, repeat=2):
                possible.setdefault((sum(a), sum(b)), set()).add(sum(x*y for x,y in zip(a,b)))
            for (c, d), values in possible.items():
                row = bounds(n, [c,c,0], [d,d,0])["parsed"]
                self.assertEqual(row["both"], (min(values), max(values)))
                self.assertEqual(row["neither"], (n-c-d+min(values), n-c-d+max(values)))

    def test_missing_or_impossible(self):
        for bad in ([1,2,0], [1,None,0], [True,1,0], [1,1,2], [5,0,0]):
            with self.assertRaises(ValueError):
                bounds(4, bad, [1,1,0])

    def test_wrapper(self):
        self.assertEqual(example(), dict(strict="format", diagnostic="reference"))
        raw = json.dumps(dict(search="x = 1", replace="x = 2"))
        result = score(raw, "x = 1", "a", "a", "x = 2")
        self.assertEqual(result, dict(strict="reference", diagnostic="reference"))

    def test_grounding(self):
        self.assertEqual(example(selected="past")["diagnostic"], "stale")
        self.assertEqual(example(old="x=1")["diagnostic"], "absent")
        self.assertEqual(example(old="xx", source="xxx")["diagnostic"], "ambiguous")

    def test_bad_envelopes(self):
        for body in ('{"search":"a","search":"x","replace":"y"}', '{}', '[]',
                     '{"search":"","replace":"y"}', '{}\n{}'):
            result = score("```json\n" + body + "\n```", "x", "a", "a", "y")
            self.assertEqual(result, dict(strict="format", diagnostic="format"))

    def test_quality(self):
        for new, verdict in (("x =", "syntax"), ("x = 1", "unchanged"),
                             ("x = 3", "different")):
            self.assertEqual(example(new=new)["diagnostic"], verdict)

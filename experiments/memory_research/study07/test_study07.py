import unittest
from itertools import product

from study07 import audit, diagnostic


class Behavior(unittest.TestCase):
    def setUp(self):
        self.base = {str(i): ["base", str(i), "suite", False, True, i >= 22]
                     for i in range(26)}
        self.rows = {k: [v.copy(), "fail", "pass", "pass", "pass", "pass", "fail"]
                     for k, v in self.base.items() if not v[-1]}

    def test_neighbor_and_recovery(self):
        self.assertIs(audit(self.base, self.rows)["prediction"], False)
        self.rows["0"][-1] = "pass"
        self.assertIs(audit(self.base, self.rows)["prediction"], True)

    def test_incomplete(self):
        del self.rows["0"]
        self.rows["1"][1] = "pass"
        self.rows["2"][3] = "fail"
        self.rows["3"][-1] = "timeout"
        self.rows["4"][-1] = None
        report = audit(self.base, self.rows)
        self.assertEqual(report["unknown"], 5)
        self.assertIsNone(report["prediction"])
        self.assertEqual(report["counts"]["invalid"], 2)

    def test_binding(self):
        for index in range(6):
            rows = {"0": [self.base["0"].copy()] + self.rows["0"][1:]}
            rows["0"][0][index] = "changed"
            with self.assertRaises(ValueError):
                audit(self.base, rows)

    def test_selection(self):
        with self.assertRaises(ValueError):
            audit(self.base, {"25": None})
        del self.base["25"]
        with self.assertRaises(ValueError):
            audit(self.base, self.rows)


class Header(unittest.TestCase):
    body = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE"

    def check(self, a, b, body=None, current=None):
        files = dict(a=a, b=b)
        windows = dict(a=[(0, len(a))], b=[])
        return diagnostic(body or self.body, files, files if current is None else current, windows)

    def test_matrix(self):
        sources = ["x = 0", "x = 1", "x = 1\nx = 1"]
        for i, j in product(range(3), repeat=2):
            expected = ("absent" if i+j == 0 else "ambiguous" if i+j > 1
                        else "hidden" if j else "parsed")
            self.assertEqual(self.check(sources[i], sources[j]), ("format", expected))

    def test_explicit(self):
        self.assertEqual(self.check("x = 1", "x = 1", "FILE a\n"+self.body),
                         ("parsed", "parsed"))
        self.assertEqual(self.check("x = 1", "x = 0", "FILE b\n"+self.body),
                         ("absent", "absent"))

    def test_refusals(self):
        for body, label in [(self.body + "\n" + self.body, "format"),
                            (self.body.replace("2", "("), "syntax"),
                            (self.body.replace("2", "1"), "invalid")]:
            self.assertEqual(self.check("x = 1", "x = 0", body), ("format", label))
        self.assertEqual(self.check("x = 1", "x = 0", current={}), ("format", "stale"))

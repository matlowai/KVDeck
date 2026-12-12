"""Check treatment isolation and computation of matched scores without inference."""
import unittest

from run import answer, grammar, letter_case
from verify import read, validate


class PanelTests(unittest.TestCase):
    def test_only_the_label_token_changes(self):
        for case in read("transfer.json")["cases"]:
            other = letter_case(case)
            self.assertEqual([i for i, (a, b) in enumerate(zip(case["tape"], other["tape"]))
                              if a != b], [7])
            self.assertEqual(len(other["tape"]), 143)
            self.assertEqual(other["middle"], case["middle"])
            self.assertEqual(other["rows"], case["rows"])
            self.assertEqual(other["blocks"], case["blocks"])
            self.assertTrue(grammar(other).endswith("/[A-J]/"))
            self.assertTrue(grammar(case).endswith("/[0-9]/"))

    def test_expected_values_are_distinct(self):
        for case, expected in zip(read("transfer.json")["cases"],
                                  [(6, 4, 3)] * 2 + [(3, 1, 7)] * 2 + [(9, 5, 3)] * 2):
            self.assertEqual(tuple(answer(case, n) for n in range(3)), expected)
            self.assertEqual(answer(case, 3), expected[-1])

    def test_actual_outcomes_are_scored_independently(self):
        cases = read("transfer.json")["cases"]
        runs = read("transfer_results.json")
        results = [validate(c, r, condition, strict=True)
                   for c, run in zip(cases, runs, strict=True)
                   for condition, r in zip(c["rows"], run["rows"], strict=True)]
        self.assertEqual(len(results), 72)
        self.assertEqual(sum(a for a, _ in results), 34)
        self.assertEqual(sum(b for _, b in results), 71)
        self.assertEqual(sum(a and b for a, b in results), 33)

import unittest

from study08 import OPEN, allocations, boundary

BLOCK = OPEN + "\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE"
DOUBLE = OPEN + "\n" + BLOCK
SOURCE = {"unit": "x = 1\n"}
VISIBLE = {"unit": [(0, 6)]}


def check(answer=DOUBLE, prompt=OPEN, pinned=SOURCE, current=SOURCE, spans=VISIBLE):
    return boundary(prompt, answer, pinned, current, spans)


class Residual(unittest.TestCase):
    def test_bounds(self):
        rows = list(allocations(21, 4, 13, 8, 4, 14))
        self.assertEqual(len(set(rows)), 15)
        self.assertIn((9, 8, 4, 6), rows)
        self.assertIn((13, 4, 4, 10), rows)
        for m, e, u, need in rows:
            self.assertEqual(m + e + u, 21)
            self.assertTrue(6 <= need <= 10)
            self.assertLess(e + need - 1, 14)
            self.assertEqual(e + need, 14)

    def test_bad_denominator(self):
        for n in (3, 4.0, True, -1):
            with self.assertRaises(ValueError):
                list(allocations(21, n, 13, 8, 4, 14))


class Boundary(unittest.TestCase):
    def test_prompt_swap(self):
        self.assertEqual(check(), ("format", "parsed"))
        self.assertEqual(check(prompt="instructions"), ("format", "unconfirmed boundary"))
        self.assertEqual(check(prompt="prefix " + OPEN)[1], "unconfirmed boundary")

    def test_controls(self):
        for body in (BLOCK, "FILE unit\n" + BLOCK):
            self.assertEqual(check(body), ("parsed", "parsed"))
        self.assertEqual(check("nothing")[1], "no opening")
        self.assertEqual(check(BLOCK + "\n" + BLOCK)[1], "multiple")
        self.assertEqual(check(DOUBLE + "\n" + BLOCK)[1], "multiple")
        self.assertEqual(check(DOUBLE + "\nextra")[1], "format")

    def test_binding(self):
        self.assertEqual(check(current={"unit": "x = 3"})[1], "stale")
        self.assertEqual(check(spans={"unit": [(0, 4)]})[1], "hidden")
        duplicate = dict(SOURCE, other="x = 1")
        self.assertEqual(check(pinned=duplicate, current=duplicate,
                               spans=dict(VISIBLE, other=[]))[1], "ambiguous")
        self.assertEqual(check(DOUBLE.replace("1", "3"))[1], "absent")
        self.assertEqual(check(DOUBLE.replace("2", "("))[1], "syntax")


if __name__ == "__main__":
    unittest.main()

import unittest
from itertools import product

from study09 import audit, fallback


def fixture():
    def arm(base, env, absent, doubles, gains):
        return dict(baseline=base, envelopes=env, unresolved=2,
                    absent=[absent, 0, 0, 0], single=[0]*4,
                    leading_double=[doubles, gains, 1, 0],
                    other_multiple=[0]*4)
    return dict(frozen_replay=True, unchanged_outside_markers=True,
                matched_boundary_only=True, unique_visible_current_block=True,
                neutral_swap_only=True,
                text=arm([75, 43, 8, 11, 54, 9, 0], 8, 4, 7, 7),
                mounted=arm([75, 67, 12, 1, 68, 12, 3], 0, 1, 1, 1))


class Recovery(unittest.TestCase):
    def test_floor(self):
        data = fixture()
        result = audit(data)
        self.assertTrue(result["feasible"])
        self.assertFalse(result["measured_tie_or_better"])
        self.assertEqual(result["arms"]["text"]["tree_gain"], 1)
        data["text"]["leading_double"][1] -= 1
        self.assertTrue(audit(data)["below_floor"])
        self.assertFalse(audit(data)["feasible"])

    def test_neutral_leak(self):
        data = fixture()
        data["mounted"]["leading_double"][3] = 1
        self.assertFalse(audit(data)["feasible"])

    def test_missing_or_inconsistent(self):
        for field, value in (("absent", [4, 1, 0, 0]), ("single", [1]*4),
                             ("unresolved", None), ("baseline", [75]*7),
                             ("leading_double", [7, 2, 3, 0])):
            data = fixture()
            data["text"][field] = value
            with self.assertRaises(ValueError):
                audit(data)
        data = fixture()
        data["unique_visible_current_block"] = False
        with self.assertRaises(ValueError):
            audit(data)

    def test_conflict(self):
        result = fallback((1, 0, 0, 0), (0, 1, 0, 0))
        self.assertEqual(result["missed_text"], (1, 1))
        with self.assertRaises(ValueError):
            fallback((0, 1, 1, 0), (1, 0, 0, 1))

    def test_exhaustive_three_pairs(self):
        # Each arm fails, parses, or matches. Group by observable margins.
        groups = {}
        for states in product(range(3), repeat=6):
            pairs = list(zip(states[::2], states[1::2]))
            def table(level):
                indices = [2*(x < level)+(y < level) for x, y in pairs]
                return tuple(indices.count(i) for i in range(4))
            groups.setdefault((table(1), table(2)), []).append(
                sum((y or x) == 2 for x, y in pairs))
        for inputs, scores in groups.items():
            self.assertEqual(fallback(*inputs)["mounted_first"],
                             (min(scores), max(scores)))

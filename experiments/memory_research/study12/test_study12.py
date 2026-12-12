import unittest
from study12 import FLAGS, STRATA, ceiling, screen


def example():
    data = dict.fromkeys(FLAGS, True)
    data["controls"] = [[26, 0, 26, 26] for _ in range(2)]
    data["cube"] = [[[0] * 4 for _ in range(4)] for _ in STRATA]
    for block, size in zip(data["cube"], STRATA):
        block[3][3] = size
    return data


class Study(unittest.TestCase):
    def test_same_margins(self):
        data = example()
        block = data["cube"][3]
        block[1] = [0, 1, 0, 0]
        block[3] = [0, 0, 1, 13]
        first = screen(data)
        self.assertTrue(first["supported"])
        self.assertEqual((first["mounted"], first["selected"]), (1, 2))
        block[1][1:3], block[3][1:3] = block[3][1:3], block[1][1:3]
        second = screen(data)
        self.assertFalse(second["supported"])
        self.assertEqual(second["selected"], 0)
        self.assertEqual(second["losses_by_tree"], [0, 0, 0, 1])

    def test_net_gain_rejected(self):
        data = example()
        data["cube"][0][1] = [0, 2, 1, 4]
        data["cube"][0][3][3] = 0
        self.assertFalse(screen(data)["supported"])

    def test_no_gain(self):
        data = example()
        data["cube"][2][0][1] = 1
        data["cube"][2][3][3] = 0
        self.assertEqual(screen(data)["switches"], 0)
        self.assertFalse(screen(data)["supported"])

    def test_controls(self):
        for key in FLAGS:
            data = example()
            data[key] = 1
            self.assertRaises(ValueError, screen, data)
        for i in range(2):
            for j in range(4):
                data = example()
                data["controls"][i][j] ^= 1
                self.assertRaises(ValueError, screen, data)

    def test_incomplete_or_invalid(self):
        for value in (14, True, -1, 15.0):
            data = example()
            data["cube"][3][3][3] = value
            self.assertRaises(ValueError, screen, data)

    def test_budget(self):
        args = (6, (2, 3), (1, 1, 2, 2))
        self.assertTrue(ceiling(*args, (3, 1, 9))["competitive"])
        result = ceiling(*args, (4, 1, 9))
        self.assertFalse(result["competitive"])
        self.assertEqual(result["required_hits"], 5)
        self.assertRaises(ValueError, ceiling, *args[:2], (1, 2, 1, 2), (3, 1, 9))

import unittest

from study13 import audit, FLAGS, sensitivity


def fixture():
    data = dict.fromkeys(FLAGS, True)
    data.update(issues=4, controls=[[4, 0, 4, 4], [4, 0, 4, 4]], rows=[
        [1, "pass", "absent", False, True, True],
        [1, "reject", "pass", True, False, True],
        [1, "fail", "fail", False, True, True],
        [1, "fail", "reject", False, False, False]])
    for name, calls in (("baseline", 0), ("policy", 3)):
        data[name] = dict(setup=[4, 8, 4, 4], mounted=[4, 6, 2, 4],
                          retry=[calls, calls * 2, 0, calls * 2],
                          following=[4, 4, 0, 4], counter=12 + calls * 2)
    return data


class Retry(unittest.TestCase):
    def test_boundary(self):
        data = fixture()
        result = audit(data)
        self.assertEqual((result["retries"], result["switches"]), (3, 1))
        self.assertEqual(result["verdict"], "supported")
        data["policy"]["following"] = [4, 5, 0, 5]
        data["policy"]["counter"] += 1
        self.assertEqual(audit(data)["verdict"], "falsified")

    def test_loss_despite_gain(self):
        data = fixture()
        data["rows"][2] = [1, "fail", "pass", True, True, False]
        data["policy"]["retry"] = [3, 6, 6, 0]
        data["policy"]["counter"] = 12
        self.assertEqual(audit(data)["losses"], 1)
        self.assertEqual(audit(data)["verdict"], "falsified")

    def test_null(self):
        data = fixture()
        data["rows"][1][-1] = False
        data["policy"]["retry"] = [3, 6, 6, 0]
        data["policy"]["counter"] = 12
        self.assertEqual(audit(data)["verdict"], "falsified")

    def test_no_denominator(self):
        data = fixture()
        for i in (0, 2):
            data["rows"][i][-2:] = [False, False]
        self.assertEqual(audit(data)["verdict"], "open")

    def test_invalid(self):
        for key, index, value in [
                (0, 2, "fail"), (1, 4, True), (2, 3, True),
                (3, 5, True), (1, 0, 2), (2, 4, None)]:
            data = fixture()
            data["rows"][key][index] = value
            self.assertEqual(audit(data)["verdict"], "open")
        for field, value in [("counter", 17), ("retry", [2, 6, 0, 6]),
                             ("setup", [4, 8, 3, 4]), ("following", None)]:
            data = fixture()
            data["policy"][field] = value
            self.assertEqual(audit(data)["verdict"], "open")

    def test_controls(self):
        for i in range(2):
            for j in range(4):
                data = fixture()
                data["controls"][i][j] += 1
                self.assertEqual(audit(data)["verdict"], "open")
        for flag in FLAGS:
            data = fixture()
            data[flag] = 1
            self.assertEqual(audit(data)["verdict"], "open")

    def test_concentration(self):
        result = sensitivity()
        self.assertEqual(result["uniform_charge"], 301272)
        threshold = result["minimum_skipped_charge"]
        self.assertLessEqual((414249 - threshold) * 26, 1270311 * 4)
        self.assertGreater((414250 - threshold) * 26, 1270311 * 4)

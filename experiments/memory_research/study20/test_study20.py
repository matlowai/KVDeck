import unittest
from unittest.mock import patch

import study20 as s


class Window(unittest.TestCase):
    def test_comparison(self):
        result = s.experiment()
        full, limited = result["unlimited"], result["window"]
        self.assertEqual(full["server"], s.base["run"]("prefix", 32)["peak"])
        self.assertEqual(full["outstanding"], 544)
        self.assertEqual(limited["before"], [4, 32])
        self.assertEqual(limited["completed"], [32, 32])
        self.assertEqual(limited["records"], [4, 1])
        self.assertEqual(limited["stalled"], 28)
        self.assertEqual(limited["outstanding"], 68)
        self.assertEqual(limited["retired"], 4032)
        self.assertEqual(result["changed_replies"], [28, 28])
        self.assertEqual([limited[k] for k in ("server", "queue", "combined")],
                         [152, 444, 596])

    def test_no_pressure(self):
        self.assertEqual(s.run(4, 4), s.run(None, 4))

    def test_order(self):
        stats, parents = s.run(4, 6)
        self.assertEqual(stats["before"], [4, 6])
        self.assertEqual(parents[1, 5], 8)
        self.assertEqual(parents[0, 5], 10)
        self.assertEqual(parents[0, 6], 11)
        self.assertEqual(s.run(None, 6)[1][0, 5], 8)

    def test_stale_queued_parent(self):
        original = s.submit

        def stale(state, c, i, parent, policy, work):
            if (c, i) == (0, 5):
                parent = 8
            return original(state, c, i, parent, policy, work)

        with patch.object(s, "submit", stale), self.assertRaises(AssertionError):
            s.run(4, 6)

    def test_bad_retries(self):
        original = s.submit
        for fault in ("wrong", "retired", "mutation"):
            def corrupt(*args):
                state, answer = original(*args)
                if answer == "retired" and fault == "retired":
                    return state, (1, 2)
                if args[1:3] == (0, 1) and answer == (1, 2):
                    if state == args[0]:
                        if fault == "wrong":
                            return state, (2, 4)
                        if fault == "mutation":
                            return s.base["initial"](), answer
                return state, answer

            with self.subTest(fault=fault), patch.object(s, "submit", corrupt):
                with self.assertRaises(AssertionError):
                    s.run(4, 6)

    def test_overflow(self):
        original = s.submit

        def duplicate(*args):
            (image, blob), reply = original(*args)
            if (args[1:3], reply) == ((0, 4), (7, 128)):
                marks, pending, rows = s.json.loads(blob)
                rows.append(rows[-1])
                blob = s.base["encode"]([marks, pending, rows])
            return (image, blob), reply

        with patch.object(s, "submit", duplicate), self.assertRaises(AssertionError):
            s.run(4, 6)


if __name__ == "__main__":
    unittest.main()

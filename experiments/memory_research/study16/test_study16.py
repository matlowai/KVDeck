import json
import os
import unittest
from unittest.mock import patch

from study16 import canonical, edit, experiment, review


class Replay(unittest.TestCase):
    def setUp(self):
        self.base = canonical(b"rate=1;end")

    def test_boundary(self):
        new, cost = edit(self.base, 0, 6, b"", b"2")
        self.assertEqual(new, canonical(b"rate=12;end", 1))
        self.assertEqual(cost, 5)
        self.assertIs(new.states[4], self.base.states[4])
        self.assertEqual(new.states[5][-1], b"12")
        self.assertNotEqual(new.states[-1], self.base.states[-1])
        self.assertIs(new.neighbor, self.base.neighbor)
        self.assertEqual((self.base.caller[1], new.caller[1]), (2, 24))

    def test_revert_rejects_old_writer(self):
        changed, _ = edit(self.base, 0, 5, b"1", b"9")
        restored, _ = edit(changed, 1, 5, b"9", b"1")
        self.assertEqual(restored, canonical(self.base.source, 2))
        with self.assertRaises(ValueError):
            edit(restored, 0, 5, b"1", b"4")

    def test_span(self):
        for start, old in [(-1, b""), (20, b""), (5, b"2"), (5, b"1;end!")]:
            with self.assertRaises(ValueError):
                edit(self.base, 0, start, old, b"1")

    def test_noop_and_invalid(self):
        root, cost = edit(self.base, 0, 5, b"1", b"1")
        self.assertIs(root, self.base)
        self.assertEqual(cost, 0)
        for value in (b"", b"x", b"\xff"):
            with self.assertRaises(ValueError):
                edit(root, 0, 5, b"1", value)

    def test_same_answer_changed_history(self):
        root, cost = edit(self.base, 0, 5, b"", b"0")
        self.assertEqual(root.caller[1], self.base.caller[1])
        self.assertNotEqual(root.caller[0], self.base.caller[0])
        self.assertEqual(cost, 5)

    def test_sequence(self):
        self.assertEqual(experiment(), dict(local_errors=4, stale_reads=4,
                                            replay=20, rebuild=40, revision=4))

    def test_gate(self):
        data = dict(parsed_6000=[2, 0, 1, 24], frozen_176_once=True,
                    independent_join=True, same_history=True)
        def verdict():
            with patch.dict(os.environ, REPLAY_LEDGER="synthetic"), patch(
                    "pathlib.Path.read_text", return_value=json.dumps(data)):
                return review()["ledger"]["verdict"]
        self.assertEqual(verdict(), "falsified")
        data["parsed_6000"] = [1, 1, 2, 23]
        self.assertEqual(verdict(), "falsified")
        data["parsed_6000"] = [0, 2, 3, 22]
        self.assertEqual(verdict(), "oracle affordable")
        data["independent_join"] = 1
        self.assertEqual(verdict(), "open")
        data["independent_join"] = True
        data["parsed_6000"][-1] += 1
        self.assertEqual(verdict(), "open")


if __name__ == "__main__":
    unittest.main()

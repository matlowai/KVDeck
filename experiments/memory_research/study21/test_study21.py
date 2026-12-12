import unittest
from unittest.mock import patch

import study21 as s


class Drain(unittest.TestCase):
    def test_neighbor_only(self):
        self.assertEqual(s.run("NN", "recheck"), ("applied", 11, 512))
        self.assertEqual(s.run("NN", "fixed"), ("conflict", 10, 256))

    def test_changed(self):
        for path, target in (("NT", 512), ("TN", 512), ("TT", 1024)):
            self.assertEqual(s.run(path, "recheck"), ("conflict", 10, target))
            self.assertEqual(s.run(path, "refresh"), ("applied", 11, target * 2))

    def test_revert_boundary(self):
        self.assertEqual(s.run("TR", "recheck"), ("applied", 11, 512))
        self.assertEqual(s.run("TR", "fixed"), ("conflict", 10, 256))

    def test_changed_retry(self):
        state = s.canonical(2, 1, 0), s.base["initial"]()[1]
        request = s.Intent(0, 1, "conditional", 0, 1)
        state, reply = s.issue(state, request, "recheck")
        self.assertEqual(reply, ("conflict", 1, 2))
        with self.assertRaises(ValueError):
            s.issue(state, request._replace(observed=2), "recheck")

    def test_duplicate_detection(self):
        original = s.issue

        def duplicate(state, request, arm):
            after, reply = original(state, request, arm)
            if request.action == "conditional" and after == state and reply != "retired":
                return original(state, request._replace(seq=6, action="T"), arm)
            return after, reply

        with patch.object(s, "issue", duplicate):
            for path in s.paths:
                with self.assertRaises(AssertionError):
                    s.run(path, "recheck")

    def test_drift_detection(self):
        original = s.issue

        def drift(state, request, arm):
            (root, blob), reply = original(state, request, arm)
            if request.action == "conditional":
                root = root._replace(neighbor=0)
            return (root, blob), reply

        with patch.object(s, "issue", drift):
            with self.assertRaises(AssertionError):
                s.run("NN", "recheck")

    def test_controls_required(self):
        original = s.run
        with patch.object(s, "run", lambda path, arm: original(path, "recheck")):
            with self.assertRaises(AssertionError):
                s.experiment()

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import review


class Review(unittest.TestCase):
    def test_repayment(self):
        result = review.assess()
        self.assertTrue(result["accepted"])
        self.assertEqual(result["common"], 5)
        self.assertEqual(result["promotions"], [4, 0, 0])
        self.assertEqual(result["fresh"]["excess"], [6, 4, -1, -6])
        self.assertEqual(result["fresh"]["break_even"], 2)
        self.assertEqual(result["wall"]["excess"], [2, 2, 1, 0])
        self.assertEqual(result["wall"]["break_even"], 3)

    def rejected(self, stage, *names):
        for name in names:
            with self.subTest(name=name):
                result = review.assess(name)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["stage"], stage)

    def test_incomplete_usage(self):
        self.rejected("stream", "truncated")
        self.rejected("journal", "counter", "unknown")

    def test_rendering_and_stop(self):
        self.rejected("replay", "position", "cutoff")

    def test_matched_but_obsolete(self):
        self.rejected("replay", "stale", "promotion")

    def test_external_controls(self):
        self.rejected("screen", "isolation", "substitution")

    def test_regression_even_at_four(self):
        result = review.assess("overwrite")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["common"], 4)
        self.assertEqual(result["reasons"], ["behind pi"])

    def test_report_never_releases(self):
        output = io.StringIO()
        with patch.object(review, "history", return_value="absent"), redirect_stdout(output):
            self.assertEqual(review.main(), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["release"], "blocked")
        self.assertEqual(report["rejected_at"], review.CONTROLS)

    def test_invalid_ledger(self):
        with patch.dict(os.environ, REPLAY_LEDGER=str(review.folder)):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(review.main(), 1)

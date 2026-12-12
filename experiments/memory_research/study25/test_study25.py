import json
import unittest
from unittest.mock import patch

import study25 as study


class Recovery(unittest.TestCase):
    def test_receipt(self):
        self.assertEqual(study.advance(b"8", 9), b"9")
        for rev in (7, 8, 10):
            with self.assertRaisesRegex(AssertionError, "receipt gap"):
                study.advance(b"8", rev)
        images, receipts, _, _ = study.capture("NN")
        for bad in (None, b"", b"true", b"10.0", b"11", b"9"):
            self.assertIsNone(study.guarded(*images[10], bad))
        self.assertIsNone(study.guarded(images[10][0], images[9][1], receipts[10]))

    def test_prefix_state(self):
        images, receipts, _, _ = study.capture("TR")
        for rev in (8, 9, 10):
            root, queue = study.guarded(*images[rev], receipts[rev])
            marks, pending, replies = json.loads(root.receipts)
            self.assertEqual(marks, [4 if rev == 10 else 0, rev - 4])
            self.assertEqual(pending[0], [] if rev == 10 else [2, 4])
            self.assertEqual(len(replies), 0 if rev == 10 else 4)
            self.assertEqual([item.parent for item in queue],
                             [8] if rev == 8 else [8, 9])

    def test_reversal(self):
        images, receipts, baseline, _ = study.capture("TR")
        self.assertEqual(baseline, ("conflict", 10, 256))
        self.assertEqual(study.resume(study.full["recover"](*images[8])), "applied")
        with patch.dict(study.s, issue=unreachable):
            self.assertEqual(study.resume(study.guarded(*images[8], receipts[10])),
                             "blocked")
        self.assertEqual(study.resume(study.guarded(*images[8], receipts[8])), "applied")

    def test_matrix(self):
        rows = study.experiment()
        lag = [r for r in rows if r.get("revision", 10) < 10]
        current = [r for r in rows if r.get("revision") == 10]
        self.assertEqual((len(rows), len(lag), len(current)), (13, 8, 4))
        self.assertEqual(sum(r["expected"] == "applied" for r in lag), 2)
        self.assertTrue(all(r["guard"] == "blocked" for r in lag))
        stale = {(r["history"], r["revision"]) for r in lag
                 if r["joint"] == "applied" and r["expected"] == "conflict"}
        self.assertEqual(stale, {("NT", 9), ("NT", 8), ("TN", 8), ("TR", 8)})
        for row in current:
            self.assertEqual(row["delayed"], ["blocked", "blocked"])
            self.assertEqual(row["guard"], row["expected"])
        self.assertIn(dict(history="mixed TR", coverage="applied", guard="blocked"),
                      rows)

    def test_equal_revision_queue_loss(self):
        images, receipts, _, _ = study.capture("NN")
        fields = json.loads(images[10][0])
        fields[5] = json.loads(images[8][0])[5]
        root, queue = study.guarded(json.dumps(fields), images[10][1], receipts[10])
        self.assertEqual(root.data.revision, 10)
        self.assertEqual([item.seq for item in queue], [5])

    def test_current_reader_fault(self):
        images, receipts, baseline, _ = study.capture("NN")
        state = study.guarded(*images[10], receipts[10])
        reply, first, following, final = study.full["drain"](*state)
        bad = final._replace(data=final.data._replace(neighbor=0))
        with patch.dict(study.full["score"].__globals__,
                        drain=lambda *args: (reply, first, following, bad)):
            with self.assertRaisesRegex(AssertionError, "final state"):
                study.full["score"]("NN", state, baseline)


def unreachable(*args):
    raise AssertionError("issued after stop")


if __name__ == "__main__":
    unittest.main()

import json
import unittest
from unittest.mock import patch

import study26 as study


class Events(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(study.experiment(), dict(
            intact=104, commits=45, updates=104, extra=59, lag_stops=59,
            joint_admits=59, prior_loss_stopped=1, queue_old_admits=14,
            replies_old_admits=104))

    def test_enqueue_without_commit(self):
        cuts = study.journal("NN")
        before, after = cuts[16:18]
        self.assertEqual(before[1], after[1])
        self.assertEqual(after[1], b"9")
        fault = study.substitute(after[0], before[0], 5)
        old = study.prior["guarded"](fault.image, fault.log, after[1])
        self.assertEqual([item.seq for item in old[1]], [5])
        self.assertIsNone(study.recover(fault, after[1], after[2]))
        self.assertEqual([item.seq for item in study.recover(*after[:3])[1]], [5, 6])

    def test_gap_closure(self):
        before, after = study.journal("TR")[-6:-4]
        self.assertEqual(before[1], after[1])
        self.assertEqual(before[3][1], after[3][1])
        for row, mark in ((before, 0), (after, 4)):
            root, _ = study.recover(*row[:3])
            self.assertEqual(json.loads(root.receipts)[0][0], mark)
        fault = study.substitute(after[0], before[0], 4)
        self.assertIsNone(study.recover(fault, after[1], after[2]))
        self.assertIsNone(study.recover(after[0], after[1], before[2]))

    def test_order_number_and_coverage(self):
        cut, rev, receipt, *_ = study.journal("TN")[-5]
        fields = json.loads(cut.image)
        fields[5].reverse()
        for fault in (cut._replace(number=cut.number - 1),
                      cut._replace(image=study.pack(fields)),
                      cut._replace(log=b"[]")):
            self.assertIsNone(study.recover(fault, rev, receipt))
        self.assertIsNone(study.recover(cut, rev, None))
        self.assertIsNone(study.recover(cut, b"9", receipt))

    def test_conflict_and_following(self):
        cuts = study.journal("TR")
        self.assertEqual(cuts[-4][4], ("conflict", 10, 256))
        self.assertEqual(cuts[-2][4], ("applied", 11, 512))
        self.assertEqual(cuts[-5][1], cuts[-4][1])
        self.assertNotEqual(cuts[-5][2], cuts[-4][2])
        root, _ = cuts[-1][3]
        bad = root._replace(data=root.data._replace(neighbor=1))
        cuts[-1] = (*cuts[-1][:3], (bad, []), None)
        with self.assertRaisesRegex(AssertionError, "suffix reader"):
            study.replay("TR", cuts, 21, cuts[21][3])

    def test_changed_retry(self):
        cuts = study.journal("NT")
        with patch.dict(study.s, issue=lambda root, *args: (root, "retired")):
            with self.assertRaisesRegex(AssertionError, "saved retry"):
                study.replay("NT", cuts, 0, cuts[0][3])


if __name__ == "__main__":
    unittest.main()

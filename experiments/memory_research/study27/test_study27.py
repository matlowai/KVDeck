import json
import unittest
from unittest.mock import patch

import study27 as study


class Outbox(unittest.TestCase):
    def setUp(self):
        self.cuts = study.p["journal"]("TR")
        self.saved = list(study.capture("TR", self.cuts))

    def test_matrix(self):
        self.assertEqual(study.experiment(), dict(
            client_writes=104, intact=104, silent_control=59, repaired=59,
            ack=48, enqueue=8, drain=3, retry=59, missing_stops=59,
            parent_stops=118, commit_stops=41, shared_silent=59))

    def test_queue_retry(self):
        before, _ = self.saved[16]
        after, slot = self.saved[17]
        restored, reply, count = study.restart(before, b"9", slot)
        self.assertEqual((restored, reply, count), (after, None, 1))
        self.assertEqual([q[1] for q in json.loads(restored.cut.image)[5]], [5, 6])
        self.assertEqual(study.restart(restored, b"9", slot), (after, None, 0))

    def test_retired_retry(self):
        before, _ = self.saved[20]
        _, slot = self.saved[21]
        old, _ = study.p["recover"](before.cut, b"10", before.receipt)
        payload = next(row[1] for row in json.loads(old.receipts)[2]
                       if row[1][:2] == [0, 1])
        restored, _, _ = study.restart(before, b"10", slot)
        root, _ = study.p["recover"](restored.cut, b"10", restored.receipt)
        request = study.p["s"]["Intent"](*payload)
        self.assertEqual(study.p["s"]["issue"](root, request, "generation"),
                         (root, "retired"))

    def test_conflict_reply(self):
        before, _ = self.saved[21]
        after, slot = self.saved[22]
        reply = ("conflict", 10, 256)
        self.assertEqual(study.restart(before, b"10", slot), (after, reply, 1))
        self.assertEqual(study.restart(after, b"10", slot), (after, reply, 0))
        fields = json.loads(slot)[0]
        fields[-1] = None
        self.assertIsNone(study.restart(before, b"10", study.encode(fields)))

    def test_preconditions_before_dispatch(self):
        before, _ = self.saved[16]
        after, slot = self.saved[17]
        fields = json.loads(slot)[0]
        fields[1] = study.fingerprint(after.cut)
        with patch.dict(study.p, step=self.fail):
            for bad in (None, slot[:-1], study.encode(fields), self.saved[18][1]):
                self.assertIsNone(study.restart(before, b"9", bad))
            self.assertIsNone(study.restart(before._replace(receipt=after.receipt),
                                            b"9", slot))
            self.assertIsNone(study.restart(after, b"9", study.encode(fields)))
            self.assertEqual(study.restart(after, b"9", slot), (after, None, 0))

    def test_shared_rollback(self):
        old, stale = self.saved[16]
        self.assertIsNone(study.restart(old, b"9", None))
        self.assertEqual(study.restart(old, b"9", stale), (old, None, 0))
        self.assertNotEqual(old, self.saved[17][0])


if __name__ == "__main__":
    unittest.main()

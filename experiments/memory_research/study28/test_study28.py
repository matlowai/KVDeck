import json
import unittest

import study28 as study


class CounterGate(unittest.TestCase):
    def setUp(self):
        self.cuts, self.disks = study.histories("TR")

    def test_matrix(self):
        self.assertEqual(study.experiment(), dict(
            server_repairs=59, intact=104, counter_writes=104, interruptions=714,
            retry_counter_writes=610, silent_outbox=59, unresolved_shared=59,
            commit_stops=41, different_equal_height=96, wrong_admits=96))

    def test_shared_loss_and_counter_loss(self):
        old, new = self.disks[16:18]
        self.assertEqual(old.revision, new.revision)
        lost = old._replace(count=new.count)
        self.assertIsNone(study.admit(lost))
        self.assertFalse(list(study.publish(lost, "TR", new.count)))
        self.assertIsNotNone(study.admit(old))

    def test_pending_enqueue(self):
        old, new = self.disks[16:18]
        pending = old._replace(slot=new.slot)
        self.assertIsNone(study.admit(pending))
        resumed = list(study.publish(pending, "TR", 18))
        self.assertEqual([x[0] for x in resumed], ["server", "counter", "ack"])
        self.assertEqual(resumed[-1], ("ack", new, None))
        self.assertEqual([q[1] for q in json.loads(resumed[0][1].server.cut.image)[5]],
                         [5, 6])
        self.assertEqual(list(study.publish(new, "TR", 18)), resumed[-1:])

    def test_pending_commit(self):
        first = self.disks[0]
        pending = first._replace(count=0, revision=b"0")
        self.assertIsNone(study.admit(pending))
        steps = list(study.publish(pending, "TR", 1))
        self.assertEqual([x[0] for x in steps], ["revision", "counter", "ack"])
        self.assertEqual(steps[-1], ("ack", first, ("applied", 1, 2)))
        self.assertFalse(list(study.publish(pending, "NN", 1)))

    def test_bad_traces(self):
        trace = list(study.publish(study.empty(), "TR", 1))
        for bad in (trace[:-2] + trace[-1:], trace[:2] + trace[1:],
                    [("slot", trace[0][1], "early")] + trace[1:],
                    trace[:-1] + [("ack", self.disks[0], None)]):
            with self.assertRaises(AssertionError):
                study.verify("TR", self.cuts, self.disks[0], bad)

    def test_matching_count_does_not_bind_content(self):
        _, others = study.histories("TN")
        for target, donor in zip(self.disks, others):
            if target.revision == donor.revision and target.server.cut != donor.server.cut:
                mixed = target._replace(server=donor.server)
                self.assertIsNone(study.admit(mixed))
                self.assertIsNotNone(study.admit(mixed._replace(slot=donor.slot)))
                return
        self.fail("missing divergent history")

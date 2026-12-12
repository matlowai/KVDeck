import json
import unittest

import study29 as study


class Recovery(unittest.TestCase):
    def setUp(self):
        self.cuts, self.states = study.history("TR")

    def test_matrix(self):
        self.assertEqual(study.experiment(), dict(
            intact=104, interruptions=714, writes=357, slot_bytes=3328,
            counter_bytes=3328, shared_stops=59, repairs=59, revision_stops=41,
            pairs=96, count_wrong=96, digest_wrong=0, count_pending=0,
            linked_pending=0, relabeled_count=96, relabeled_digest=0))

    def test_changed_reply_after_publication(self):
        current = self.states[1]
        fields = json.loads(current.disk.slot)[0]
        fields[-1] = ["wrong"]
        changed = current._replace(disk=current.disk._replace(slot=study.out["encode"](fields)))
        self.assertEqual(study.base["admit"](changed.disk)[1], ("wrong",))
        self.assertIsNone(study.admit(changed))
        self.assertFalse(list(study.publish(changed, "TR", 1)))

    def test_changed_reply_before_publication_exposes_limit(self):
        old, current = self.states[:2]
        fields = json.loads(current.disk.slot)[0]
        fields[-1] = ["wrong"]
        disk = current.disk._replace(count=0, slot=study.out["encode"](fields))
        changed = current._replace(disk=disk, anchor=old.anchor)
        trace = list(study.publish(changed, "TR", 1))
        self.assertEqual([row[0] for row in trace], ["counter", "ack"])
        self.assertEqual(trace[-1][2], ("wrong",))
        self.assertNotEqual(trace[-1][2], self.cuts[0][4])

    def test_pending_witness(self):
        old, current = self.states[17:19]
        pending = current._replace(anchor=old.anchor, disk=current.disk._replace(count=17))
        self.assertIsNone(study.admit(pending))
        self.assertEqual(list(study.publish(pending, "TR", 18)),
                         [("counter", current, None), ("ack", current, None)])
        broken = pending._replace(witness=bytes(32))
        self.assertFalse(list(study.publish(broken, "TR", 18)))

    def test_shared_loss_including_anchor(self):
        old, current = self.states[17:19]
        lost = study.swap(current, old)
        self.assertIsNone(study.admit(lost))
        self.assertIsNotNone(study.admit(old))

    def test_no_repair_write_with_wrong_anchor(self):
        old, current = self.states[17:19]
        lost = current._replace(disk=current.disk._replace(server=old.disk.server),
                                anchor=old.anchor)
        self.assertFalse(list(study.publish(lost, "TR", 18)))


if __name__ == "__main__":
    unittest.main()

import json
import unittest

import study31 as s


class Recovery(unittest.TestCase):
    def setUp(self):
        self.states = s.prior["history"]("TR")[1]

    def trace(self, n):
        return list(s.publish(s.State(self.states[n - 1]), "TR", n))

    def test_matrix(self):
        self.assertEqual(s.experiment(), dict(
            intact=104, writes=461, interruptions=922, stops=253, stale_checksum=253,
            restored_slot=104, restored_server=104, restored_revision=45,
            repair_interruptions=506, nulls=112, request=253, result=253,
            frame_bytes=1230, peak=21, repair_bytes=60466, pairs=96,
            shared=59, revision=41, single=59))

    def test_null(self):
        trace = self.trace(18)
        pending = trace[-3][1]
        fault = s.State(s.old["alter"](pending.saved), pending.intent)
        self.assertEqual(pending.intent[:6], b"\x00\x04null")
        self.assertIsNone(s.read(fault))
        self.assertEqual(list(s.publish(fault, "TR", 18)),
                         [("restore", pending, None),
                          ("counter", s.State(self.states[18]), None),
                          ("ack", s.State(self.states[18]), None)])

    def test_wrong_retry(self):
        pending = self.trace(18)[2][1]
        fault = s.State(s.old["alter"](pending.saved), pending.intent)
        for path, n in (("TN", 18), ("TR", 17), ("TR", 19)):
            s.refuse(fault, path, n)

    def test_bad_frame(self):
        pending = self.trace(18)[2][1]
        altered = s.old["alter"](pending.saved)
        record = pending.intent
        for bad in (record[:-1], record[:1], b"\xff\xff" + record[2:],
                    record[:2] + b"true" + record[6:]):
            s.refuse(s.State(altered, bad), "TR", 18)

    def test_stale_checksum(self):
        pending = self.trace(18)[2][1]
        disk = pending.saved.disk
        fields, checksum = json.loads(disk.slot)
        fields[-1] = ["wrong"]
        broken = disk._replace(slot=s.pack([fields, checksum]))
        fault = s.State(pending.saved._replace(disk=broken), pending.intent)
        self.assertEqual(list(s.publish(fault, "TR", 18))[0], ("restore", pending, None))
        broken = disk._replace(slot=s.pack([fields, "invalid"]))
        s.refuse(s.State(pending.saved._replace(disk=broken), pending.intent), "TR", 18)

    def test_forged_authority(self):
        pending = self.trace(1)[2][1]
        altered = s.old["alter"](pending.saved)
        slot = altered.disk.slot
        forged = s.State(altered, s.frame(slot) + s.old["commitment"](b"0", slot))
        self.assertEqual(list(s.publish(forged, "TR", 1))[-1][2], ("wrong",))

    def test_total_rollback(self):
        previous = s.read(s.State(self.states[17]))
        self.assertIsNotNone(previous)
        self.assertNotEqual(previous, s.read(s.State(self.states[18])))


if __name__ == "__main__":
    unittest.main()

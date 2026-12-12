import json
import unittest

import study32 as s


class Recovery(unittest.TestCase):
    def setUp(self):
        self.states = s.prior["history"]("TR")[1]
        self.good = s.committed(self.states[18])
        self.bad = s.State(s.Base(s.old["alter"](self.states[18])), self.good.last)

    def test_matrix(self):
        self.assertEqual(s.experiment(), dict(
            cleared_stops=104, counter_bytes=1230, cuts=208, exact=104,
            expired=441, intact_cuts=922, mixed=208, nulls=56, pairs=96,
            peak=21, pending=253, restore_bytes=24722, revision=41,
            single=59, writes=461))

    def test_pending_gates(self):
        self.assertEqual(s.pending["experiment"](), dict(
            intact=104, writes=461, interruptions=922, stops=253, stale_checksum=253,
            restored_slot=104, restored_server=104, restored_revision=45,
            repair_interruptions=506, nulls=112, request=253, result=253,
            frame_bytes=1230, peak=21, repair_bytes=60466, pairs=96,
            shared=59, revision=41, single=59))

    def test_null(self):
        self.assertEqual(self.good.last, b"\x00\x04null")
        self.assertEqual(list(s.publish(self.bad, "TR", 18)), [
            ("restore", self.good, None), ("ack", self.good, None)])
        self.assertEqual(list(s.publish(self.good, "TR", 18)),
                         [("ack", self.good, None)])

    def test_bad_authority(self):
        saved = self.bad.base.saved
        for last in (b"", b"\x00\x03null", b"\x00\x04true", s.frame(saved.disk.slot)):
            s.refuse(s.State(self.bad.base, last), "TR", 18)
        for field in ("anchor", "witness"):
            changed = saved._replace(**{field: bytes(32)})
            s.refuse(s.State(s.Base(changed), self.good.last), "TR", 18)

    def test_wrong_request(self):
        for path, n in (("TN", 18), ("TR", 17), ("TR", 19), ("TR", 18.0)):
            s.refuse(self.bad, path, n)

    def test_bad_checksum(self):
        saved = self.bad.base.saved
        fields = json.loads(saved.disk.slot)[0]
        disk = saved.disk._replace(slot=s.pack([fields, "invalid"]))
        s.refuse(s.State(s.Base(saved._replace(disk=disk)), self.good.last), "TR", 18)

    def test_prepare_expires_even_before_slot(self):
        step = next(s.publish(self.good, "TR", 19))[1]
        self.assertEqual(step.base.saved, self.good.base.saved)
        self.assertEqual(step.last, b"")
        s.refuse(step, "TR", 18)

    def test_joint_rollback_still_invisible(self):
        previous = s.committed(self.states[17])
        self.assertIsNotNone(s.read(previous))
        self.assertNotEqual(s.read(previous), s.read(self.good))


if __name__ == "__main__":
    unittest.main()

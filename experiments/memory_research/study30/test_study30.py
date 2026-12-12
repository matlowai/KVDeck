import unittest

import study30 as study


class Recovery(unittest.TestCase):
    def setUp(self):
        self.cuts, self.states = study.prior["history"]("TR")

    def trace(self, n):
        return list(study.publish(study.State(self.states[n - 1]), "TR", n))

    def test_matrix(self):
        self.assertEqual(study.experiment(), dict(
            intact=104, writes=461, extra_bytes=6892, peak_extra=34,
            interruptions=922, prior_interruptions=714, pairs=96,
            repairs=59, shared_stops=59, revision_stops=41,
            refused_slot=104, refused_server=104, refused_revision=45,
            wrong_server=104, wrong_revision=45, wrong_null=56, prior_stops=104))

    def test_null_reply(self):
        trace = self.trace(18)
        pending = trace[-3][1]
        changed = study.alter(pending.saved)
        self.assertIsNone(trace[-1][2])
        self.assertEqual(list(study.prior["publish"](changed, "TR", 18))[-1][2],
                         ("wrong",))
        self.assertFalse(list(study.publish(study.State(changed, pending.intent),
                                            "TR", 18)))
        self.assertEqual(list(study.publish(pending, "TR", 18)), trace[-2:])

    def test_prepare_blocks_conflict_and_previous_reader(self):
        trace = self.trace(18)
        prepared = trace[0][1]
        self.assertIsNotNone(study.read(study.State(prepared.saved)))
        self.assertIsNone(study.read(prepared))
        for path, n in (("TN", 18), ("TR", 17), ("TR", 19)):
            self.assertFalse(list(study.publish(prepared, path, n)))
        self.assertEqual(list(study.publish(prepared, "TR", 18)), trace[1:])

    def test_source_and_result_binding(self):
        trace = self.trace(1)
        pending = trace[2][1]
        disk = pending.saved.disk
        self.assertEqual(pending.intent, study.commitment(b"0", disk.slot))
        self.assertNotEqual(pending.intent, study.commitment(b"1", disk.slot))
        for intent in (b"", self.trace(2)[0][1].intent):
            self.assertFalse(list(study.publish(study.State(pending.saved, intent),
                                                "TR", 1)))
        changed = pending.saved._replace(disk=disk._replace(revision=b"2"))
        self.assertFalse(list(study.publish(study.State(changed, pending.intent),
                                            "TR", 1)))

    def test_after_commit(self):
        for n, saved in enumerate(self.states[1:], 1):
            fault = study.State(study.alter(saved))
            self.assertIsNone(study.read(fault))
            self.assertFalse(list(study.publish(fault, "TR", n)))

    def test_trust_boundary(self):
        pending = self.trace(1)[2][1]
        changed = study.alter(pending.saved)
        forged = study.State(changed, study.commitment(b"0", changed.disk.slot))
        self.assertEqual(list(study.publish(forged, "TR", 1))[-1][2], ("wrong",))

    def test_full_rollback_remains_invisible(self):
        old = study.State(self.states[17])
        self.assertIsNotNone(study.read(old))
        self.assertNotEqual(study.read(old), study.read(study.State(self.states[18])))


if __name__ == "__main__":
    unittest.main()

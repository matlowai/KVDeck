import json
import unittest
from unittest.mock import patch

import study23 as study


class Restart(unittest.TestCase):
    def test_matrix(self):
        results = study.experiment()
        for policy, modes in results.items():
            for mode, cases in modes.items():
                failed = {p for p, row in cases.items() if not row["matches"]}
                expected = policy == "trust" and mode == "rollback"
                self.assertEqual(failed, {"TR", "NT", "TN"} if expected else set())

    def test_only_counter_changes(self):
        for path, counter in zip(("NN", "TR", "NT", "TN"), (8, 10, 9, 9)):
            intact, log = study.prepare(path, "trust", False)
            faulty, other = study.prepare(path, "trust", True)
            self.assertEqual(log, other)
            fields = json.loads(intact)
            self.assertEqual(fields[3], counter)
            fields[3] = 8
            self.assertEqual(fields, json.loads(faulty))

    def test_restoration(self):
        trust = study.run("TR", "trust", True)
        rebuild = study.run("TR", "rebuild", True)
        self.assertEqual((trust["decision"], trust["final"]), ("applied", 1024))
        self.assertEqual((rebuild["decision"], rebuild["final"]), ("conflict", 512))

    def test_neighbor_only(self):
        for policy in ("trust", "rebuild"):
            row = study.run("NN", policy, True)
            self.assertEqual((row["generation"], row["decision"]), (8, "applied"))

    def test_partial_loss(self):
        image, log = study.prepare("TR", "rebuild", True)
        with self.assertRaisesRegex(AssertionError, "endpoint"):
            study.reopen(image, json.dumps(json.loads(log)[:-1]), "rebuild")

    def test_paired_loss_escapes(self):
        image, log = study.prepare("TR", "rebuild", True)
        truncated = json.dumps(json.loads(log)[:-2])
        root, queue = study.reopen(image, truncated, "rebuild")
        self.assertEqual(study.drain(root, queue)[0][0], "applied")
        self.assertEqual(study.s["replay"]("TR", "generation")[0], "conflict")

    def test_duplicate_effect(self):
        root, queue = study.reopen(*study.prepare("NN", "trust", False), "trust")

        def duplicate(state, request, arm):
            after, reply = study.issue(state, request, arm)
            if after == state:
                after = after._replace(generation=after.generation + 1)
            return after, reply

        with self.assertRaisesRegex(AssertionError, "duplicate"):
            study.drain(root, queue, duplicate)

    def test_reader_and_neighbor(self):
        original = study.drain
        for damage in (dict(neighbor=0), dict(caller=())):
            def corrupt(root, queue):
                reply, first, following, final = original(root, queue)
                final = final._replace(data=final.data._replace(**damage))
                return reply, first, following, final

            with patch.object(study, "drain", corrupt):
                with self.assertRaisesRegex(AssertionError, "final data"):
                    study.run("NT", "rebuild", True)


if __name__ == "__main__":
    unittest.main()

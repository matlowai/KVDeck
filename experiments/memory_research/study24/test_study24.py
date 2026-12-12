import json
import unittest
from collections import Counter
from unittest.mock import patch

import study24 as study


class Coverage(unittest.TestCase):
    def test_matrix(self):
        rows = study.experiment()
        self.assertEqual(len(rows), 16)
        self.assertEqual({(r["history"], tuple(r["missing"])) for r in rows},
                         {(p, m) for p in ("NN", "NT", "TN", "TR")
                          for m in ((), (9,), (10,), (9, 10))})
        damaged = [r for r in rows if r["missing"]]
        self.assertEqual(Counter(r["sparse"] for r in damaged),
                         dict(applied=3, conflict=2, stale=1, blocked=6))
        self.assertEqual(Counter(r["expected"] for r in damaged
                                 if r["full"] == "blocked"),
                         dict(applied=3, conflict=9))

    def test_reversal(self):
        image, journal, baseline = study.fixture("TR")
        rows = json.loads(journal)[:-2]
        self.assertEqual(baseline, ("conflict", 10, 256))
        old = study.control(image, rows)
        self.assertEqual(study.value(study.drain(*old)[3].data), 1024)
        self.assertIsNone(study.recover(image, json.dumps(rows)))
        with self.assertRaisesRegex(AssertionError, "counter"):
            study.score("TR", old, baseline)

    def test_neighbor_loss_stops_before_drain(self):
        image, journal, baseline = study.fixture("NN")
        rows = json.loads(journal)
        self.assertEqual(rows[-2:], [[9, [256, 0], [256, 1]],
                                     [10, [256, 1], [256, 2]]])
        with patch.object(study, "drain") as spy:
            recovered = study.recover(image, json.dumps(rows[:-1]))
            self.assertEqual(study.score("NN", recovered, baseline), "blocked")
            spy.assert_not_called()

    def test_equal_length_corruption(self):
        image, journal, _ = study.fixture("NT")
        for replacement in ([9, [256, 1], [512, 1]],
                            [10, [255, 1], [512, 1]],
                            [10, [256, 1], [513, 1]]):
            rows = json.loads(journal)
            rows[-1] = replacement
            self.assertIsNone(study.recover(image, json.dumps(rows)))

    def test_reader_and_neighbor(self):
        image, journal, baseline = study.fixture("TN")
        state = study.recover(image, journal)
        a, b, c, final = study.drain(*state)
        for damage in (dict(caller=()), dict(neighbor=0)):
            bad = final._replace(data=final.data._replace(**damage))
            with patch.object(study, "drain", return_value=(a, b, c, bad)):
                with self.assertRaisesRegex(AssertionError, "final state"):
                    study.score("TN", state, baseline)

    def test_untrusted_revision_boundary(self):
        image, journal, baseline = study.fixture("TR")
        fields = json.loads(image)
        fields[1] = 8
        state = study.recover(json.dumps(fields), json.dumps(json.loads(journal)[:-2]))
        self.assertEqual(baseline[0], "conflict")
        self.assertEqual(study.drain(*state)[0][0], "applied")

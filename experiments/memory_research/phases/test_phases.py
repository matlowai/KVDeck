import importlib.util
from pathlib import Path
import unittest

from phases import PHASES, Unattributable, journal

source = Path(__file__).resolve().parents[1] / "capture" / "capture.py"
spec = importlib.util.spec_from_file_location("prior_capture", source)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def counters(admitted, completed, fresh, cached, generated):
    return dict(requests_admitted_total=admitted, requests_completed_total=completed,
                prefill_tokens_total=fresh, cache_reused_tokens_total=cached,
                generated_tokens_total=generated, requests_failed_total=0,
                requests_cancelled_total=0, prompt_checkpoints_total=2)


def request(key, start, logical, cached, generated, **extra):
    evidence = dict(messages=["sample"], revisions=[1], tools=["read"],
                    template="plain", positions=[0], tokens=[1], sampling={"seed": 1})
    usage = dict(prompt_tokens=logical, completion_tokens=generated,
                 prompt_tokens_details=dict(cached_tokens=cached))
    row = prior.capture("D", key, evidence, usage)
    return dict(row, start=start, end=start + 2, **extra)


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            request("a", 0, 3, 0, 1, kind="extract", body=2, primer=0, sentinel=1),
            request("b", 4, 8, 6, 4),
            request("c", 12, 7, 2, 1, kind="extract", body=4, primer=2, sentinel=1),
            request("d", 20, 5, 5, 2),
        ]
        snapshots = [
            counters(2, 1, 9, 7, 3), counters(3, 1, 12, 7, 4),
            counters(4, 2, 14, 13, 8), counters(4, 2, 14, 13, 8),
            counters(5, 2, 19, 15, 9), counters(5, 2, 19, 15, 9),
            counters(6, 3, 19, 20, 11),
        ]
        groups = [["a"], ["b"], [], ["c"], [], ["d"]]
        self.spans = [
            dict(phase=name, start=i*4, end=i*4+4, request_ids=groups[i],
                 before=snapshots[i].copy(), after=snapshots[i+1].copy())
            for i, name in enumerate(PHASES)
        ]

    def reject(self):
        with self.assertRaises(Unattributable):
            journal(self.rows, self.spans)

    def test_warm_stream(self):
        receipts = journal(reversed(self.rows), self.spans)
        self.assertEqual([r["phase"] for r in receipts], list(PHASES))
        self.assertEqual([r["counts"]["logical"] for r in receipts], [3, 8, 0, 7, 0, 5])
        self.assertEqual(receipts[3]["counts"]["completed"], 0)
        self.assertEqual(receipts[-1]["counts"]["fresh"], 0)

    def test_unknown_cache_even_with_balanced_interval(self):
        self.rows[1].update(fresh=None, cached=None)
        self.reject()

    def test_missing_snapshot(self):
        del self.spans[2]["after"]["generated_tokens_total"]
        self.reject()

    def test_duplicate_capture(self):
        self.rows.append(self.rows[0].copy())
        self.reject()

    def test_reused_join(self):
        self.spans[2]["request_ids"].append("b")
        self.reject()

    def test_leftover(self):
        self.rows.append(request("e", 24, 1, 0, 1))
        self.reject()

    def test_reset(self):
        self.spans[-1]["after"]["prompt_checkpoints_total"] = 1
        self.reject()

    def test_boundary_reset_with_valid_local_delta(self):
        for side in ("before", "after"):
            self.spans[-1][side]["prefill_tokens_total"] -= 1
        self.reject()

    def test_overlap(self):
        self.spans[2]["start"] -= 1
        self.reject()

    def test_mixed_interval(self):
        self.spans[1].update(phase="turn", end=16, after=self.spans[3]["after"],
                             request_ids=["b", "c"])
        del self.spans[2:4]
        self.reject()

    def test_overlapping_requests(self):
        self.rows.append(request("e", 21, 1, 0, 1))
        self.spans[-1]["request_ids"].append("e")
        self.spans[-1]["after"] = counters(7, 4, 20, 20, 12)
        self.reject()
        self.rows[-1].update(start=22, end=24)
        journal(self.rows, self.spans)

    def test_extraction_components(self):
        for field, value in (("primer", 0), ("sentinel", 0), ("body", True)):
            with self.subTest(field=field):
                original = self.rows[2][field]
                self.rows[2][field] = value
                self.reject()
                self.rows[2][field] = original

    def test_wrong_split_same_logical(self):
        self.rows[-1].update(fresh=1, cached=4)
        self.reject()

    def test_generation_drift(self):
        self.spans[-1]["after"]["generated_tokens_total"] += 1
        self.reject()

    def test_extraction_in_chat(self):
        self.spans[3]["phase"] = "chat"
        self.reject()

    def test_missing_primer_is_unknown(self):
        del self.rows[0]["primer"]
        self.reject()

import json
import os
from pathlib import Path
import unittest

from economics import BASE, analyze, capture, phases, reader


def fixture():
    a, b = [reader.Ref("local", 1, p, "new") for p in ("a", "b")]
    manifest = dict(prepare=[("base", 6)], publication=[("edit", 4)],
                    reader_count=3, owner="local", generation=1, current={"a": "new", "b": "new"},
                    dirty=[], packs={"shared": ([a, b], 4)}, fallback={})

    def make(arm):
        kv = arm == "D"
        counters = dict.fromkeys(phases.COUNTERS.values(), 0)
        spans, rows = [], []
        tick = 0
        for i, phase in enumerate(BASE + ("follow-up",)*3):
            span = dict(phase=phase, start=tick, before=counters.copy(),
                        verified=True, request_ids=[])
            if i >= 6:
                span["reads"] = [[a], [b], [a]][i-6]
            calls = []
            if kv and i in (0, 4, 6):
                fresh = {0: 6, 4: 4, 6: 3}[i]
                logical = max(4, fresh)
                calls.append(dict(kind="extract", body=logical-2, primer=1,
                                  sentinel=1, generated=1, fresh=fresh,
                                  cached=logical-fresh, logical=logical,
                                  pack={0: "base", 4: "edit", 6: "shared"}[i]))
            if phase in ("chat", "follow-up"):
                fresh = ({1: 2}.get(i, 1) if kv else {1: 5, 2: 2}.get(i, 6))
                calls.append(dict(logical=8, fresh=fresh, cached=8-fresh,
                                  generated=2, finish_reason="stop", cutoff=False,
                                  evidence=capture.digest(max(2, i))))
            for row in calls:
                key = arm + str(len(rows))
                row.update(request_id=key, start=tick, end=tick+1, arm=arm,
                           phase=phase, ok=True)
                tick += 1
                rows.append(row)
                span["request_ids"].append(key)
                for field, counter in phases.COUNTERS.items():
                    counters[counter] += phases.usage(row)[field]
            tick += 1 if kv or i < 6 else 2
            span.update(end=tick, after=counters.copy())
            spans.append(span)
        return dict(arm=arm, verified=True, requests=rows, intervals=spans,
                    model="same", policy="fixed", budget="equal", task="edit",
                    cache_schedule="reset then reuse", clock_unit="ticks", outcome="same")
    return make("C"), make("D"), manifest


class Economics(unittest.TestCase):
    def test_repayment(self):
        result = analyze(*fixture())
        self.assertEqual(result["promotion_logical"], [4, 0, 0])
        self.assertEqual(result["fresh"]["excess"], [6, 4, -1, -6])
        self.assertEqual(result["fresh"]["break_even"], 2)
        self.assertEqual(result["wall"]["excess"], [2, 2, 1, 0])
        self.assertEqual(result["wall"]["break_even"], 3)
        d = result["costs"]["D"]
        self.assertEqual([d[k]["fresh"] for k in ("prepare", "cold", "warm",
                                                  "publication")], [6, 2, 1, 4])
        self.assertEqual(d["total"]["fresh"], 19)

    def test_no_crossing(self):
        c, d, m = fixture()
        for lane in (c, d):
            lane["intervals"] = lane["intervals"][:-2]
            lane["requests"] = lane["requests"][:-2]
        self.assertRaises(ValueError, analyze, c, d, m)
        m["reader_count"] = 1
        result = analyze(c, d, m)
        for key in ("fresh", "wall"):
            self.assertIsNone(result[key]["break_even"])
            self.assertLess(result[key]["final_saving"], 0)

    def test_negative_initial_excess_and_reversal(self):
        c, d, m = fixture()
        for i, span in enumerate(c["intervals"]):
            span["start"] += 3 if i else 0
            span["end"] += 3
        for row in c["requests"]:
            row["start"] += 3
            row["end"] += 3
        d["intervals"][-1]["end"] += 5
        wall = analyze(c, d, m)["wall"]
        self.assertEqual(wall["break_even"], 0)
        self.assertEqual(wall["excess"], [-1, -1, -2, 2])
        self.assertEqual(wall["final_saving"], -2)

    def test_reject_failures_and_missing_usage(self):
        for field, value in (("fresh", None), ("cached", False), ("generated", 0),
                             ("ok", False), ("cutoff", True), ("finish_reason", "length"),
                             ("evidence", capture.digest("changed"))):
            c, d, m = fixture()
            d["requests"][-1][field] = value
            self.assertRaises(ValueError, analyze, c, d, m)
        c, d, m = fixture()
        d["intervals"][-1]["verified"] = False
        self.assertRaises(ValueError, analyze, c, d, m)

    def test_reject_history_or_mismatched_policy(self):
        for field, value in (("arm", "B"), ("policy", "other"),
                             ("outcome", "different"), ("verified", False)):
            c, d, m = fixture()
            c[field] = value
            if field == "arm":
                d["arm"] = "E"
            self.assertRaises(ValueError, analyze, c, d, m)

    def test_promotion_join(self):
        for cost in (None, 3, 5):
            c, d, m = fixture()
            m["packs"]["shared"] = (m["packs"]["shared"][0], cost)
            self.assertRaises(ValueError, analyze, c, d, m)
        c, d, m = fixture()
        m["current"]["b"] = "stale"
        self.assertRaises(ValueError, analyze, c, d, m)

    def test_publication_cannot_also_be_promoted(self):
        c, d, m = fixture()
        publication = next(r for r in d["requests"] if r["phase"] == "publication")
        publication["pack"] = "shared"
        m["publication"] = [("shared", 4)]
        self.assertRaises(ValueError, analyze, c, d, m)

    def test_optional_history(self):
        path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
        if "REPLAY_LEDGER" not in os.environ and not path.exists():
            self.skipTest("optional history absent")
        data = json.loads(path.read_text(), object_pairs_hook=reader.transport._unique)
        self.assertEqual(reader.replay(data)["deferred_logical"], 18435)
        self.assertRaises(ValueError, analyze, data["pi"], data["kvdeck"], {})


if __name__ == "__main__":
    unittest.main()

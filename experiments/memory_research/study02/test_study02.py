import unittest
from copy import deepcopy

from study02 import audit, index

checks = dict.fromkeys("revisions payloads question model greedy_seed allowance warm_policy".split(), True)


def sample(order, packed=False, misses=()):
    phases = ("C00 C01 anchor stable source0 D00 D01 source1 D10 C10" if order == "CD"
              else "anchor stable source0 D00 D01 C00 C01 C10 source1 D10").split()
    if packed:
        phases.remove("stable")
    rows = []
    for n in phases:
        cost = dict(anchor=0, stable=193, source0=449 if packed else 257,
                    source1=449 if packed else 257, D00=32, D01=12, D10=32)
        fresh = cost.get(n, 483 if packed and n != "C01" else 0)
        row = dict(phase=n, logical=600, fresh=fresh, cached=600-fresh,
                   generated=1, wall_s=0.02)
        if n.startswith(("C", "D")):
            row.update(correct=n not in misses, stop="stop", generated=8)
        rows.append(row)
    return dict(rows=rows, order=order, case="sequence" if packed else "split_sequence",
                chats=6, exact=6-len(misses), MeanGen=8, MaxGen=8,
                Cutoffs=0, balanced=True, released=True)


def run_case(candidate, verified=checks):
    return audit(sample("DC", True), sample("DC", misses=("D00", "D01")),
                 candidate, verified=verified)


class Recovery(unittest.TestCase):
    def test_full(self):
        data = sample("CD")
        original = deepcopy(data)
        result = run_case(data)
        self.assertEqual(data, original)
        self.assertTrue(result["prediction"])
        self.assertEqual(result["candidate"]["cells"]["D0"],
                         dict(exact=2, calls=2, generated=19, fresh=494, wall_ms=100))
        self.assertEqual(result["candidate"]["fresh"]["D"], 783)
        self.assertEqual(result["order_pairs"]["D01"]["exact_delta"], 1)

    def test_partial_or_null(self):
        for misses in (("D00",), ("D01",), ("D00", "D01")):
            result = run_case(sample("CD", misses=misses))
            self.assertFalse(result["recovery"])
            self.assertFalse(result["prediction"])

    def test_displaced_error(self):
        result = run_case(sample("CD", misses=("C10",)))
        self.assertTrue(result["recovery"])
        self.assertFalse(result["quality"])
        self.assertFalse(result["prediction"])
        self.assertEqual(result["order_pairs"]["C10"]["exact_delta"], -1)

    def test_independent_bounds(self):
        for phase, extra, changed, total in (("stable", 191, True, False),
                                             ("source1", 192, False, True)):
            data = sample("CD")
            rows = index(data)
            rows[phase]["fresh"] += extra
            rows[phase]["cached"] -= extra
            if phase == "source1":
                rows["stable"].update(fresh=190, cached=410)
            result = run_case(data)
            self.assertEqual((result["changed_bound"], result["total_bound"]), (changed, total))
            self.assertFalse(result["prediction"])

    def test_receipts(self):
        for field, value in (("balanced", False), ("released", None), ("Cutoffs", 1),
                             ("exact", 5), ("order", "DC"), ("MaxGen", 9)):
            with self.assertRaises(ValueError):
                run_case(dict(sample("CD"), **{field: value}))
        for change in (dict(cached=0), dict(stop="length"), dict(logical=601, cached=601)):
            data = sample("CD")
            data["rows"][0].update(change)
            with self.assertRaises(ValueError):
                run_case(data)

    def test_chronology(self):
        for data in (sample("CD"), sample("DC")):
            if data["order"] == "CD":
                data["rows"].insert(3, data["rows"][3])
            data["order"] = "CD"
            with self.assertRaises(ValueError):
                run_case(data)

    def test_missing(self):
        with self.assertRaises(ValueError):
            run_case(None)
        for key in checks:
            incomplete = checks.copy()
            del incomplete[key]
            with self.assertRaises(ValueError):
                run_case(sample("CD"), incomplete)

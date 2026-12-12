"""Fixed-history retry audit. Inputs are aggregate counts only."""
from fractions import Fraction
import json
import os
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study13" / "study13.py"))
require, counts = prior["require"], prior["counts"]
BUDGETS = ("6000", "16000", "48000", "full")
FLAGS = {"frozen_pairs_once", "independent_margins", "same_history"}
# Calls, text parses, mounted parses, text hits, mounted hits, text fresh, mounted chat
LATEST = [(31, 10, 27, 2, 3, 59412, 14359),
          (65, 37, 57, 7, 11, 263953, 26113),
          (58, 36, 56, 7, 8, 563476, 23281),
          (22, 12, 22, 4, 6, 414249, 9841)]


def totals(rows):
    for row in rows:
        n, tp, mp, t, m, fresh, chat = counts(row, 7)
        require(n > 0 and t <= tp <= n and m <= mp <= n)
    return tuple(map(sum, zip(*rows)))


def uniform(rows):
    return sum(Fraction(row[5] * (row[0] - row[4]), row[0]) for row in rows)


def floor_cost(rows, cap):
    """Lower bound if each skipped call can hide at most cap positions."""
    return sum(max(0, row[5] - cap * row[4]) for row in rows)


def latest():
    require(totals(LATEST) == (176, 95, 162, 20, 28, 1301090, 73594))
    budget = prior["prior"]["ceiling"](176, (20, 28), (16, 4, 12, 144),
                                      (1301090, 73594, 1223408))["extra_budget"]
    lo, hi = 0, max(row[5] for row in LATEST)
    require(floor_cost(LATEST, hi) <= budget)
    while lo < hi:
        mid = (lo + hi) // 2
        if floor_cost(LATEST, mid) <= budget:
            hi = mid
        else:
            lo = mid + 1
    return dict(pairs=176, budget=budget, uniform=str(uniform(LATEST)),
                minimum_peak=lo, floor_at_peak=floor_cost(LATEST, lo),
                floor_one_below=floor_cost(LATEST, lo - 1))


def score(data):
    require(type(data) is dict and set(data) == FLAGS | {"margins", "joined"})
    require(all(data[k] is True for k in FLAGS))
    for key in ("margins", "joined"):
        require(type(data[key]) is dict and set(data[key]) == set(BUDGETS))
    rows = [data["margins"][k] for k in BUDGETS]
    require(totals(rows) == (161, 90, 150, 18, 26, 1274033, 67142))
    joint = []
    retained = 0
    for key, row in zip(BUDGETS, rows):
        n, _, mp, t, m, fresh, _ = row
        both, text, mounted, neither, skip, keep = counts(data["joined"][key], 6)
        require(both + text + mounted + neither == n)
        require(both + text == t and both + mounted == m)
        require(skip + keep == fresh)
        require((m or not skip) and (n > m or not keep))
        joint.append((both, text, mounted, neither))
        retained += keep
        if key == "full":
            require((n, mp, m, fresh) == (22, 22, 6, 414249))
            full_skip = skip
    require(tuple(map(sum, zip(*joint))) == (14, 4, 12, 131))
    limits = prior["sensitivity"]()
    ok = full_skip >= limits["minimum_skipped_charge"] and retained <= limits["budget"]
    return dict(verdict="fixed-history feasible" if ok else "falsified",
                full_skipped=full_skip, retained=retained, retries=limits["retries"],
                allowance=limits["budget"], uniform=str(uniform(rows)),
                mounted_rate=str(Fraction(1270311, 26)),
                best_rate=str(Fraction(1270311 + retained, 30)))


def from_ledger():
    try:
        path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
        return score(json.loads(path.read_text(encoding="utf-8"),
                                object_pairs_hook=prior["unique"]))
    except (OSError, ValueError, RecursionError):
        return dict(verdict="open", reason="missing or inconsistent join")


if __name__ == "__main__":
    print(from_ledger())
    print(latest())

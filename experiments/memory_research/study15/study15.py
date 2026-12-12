"""Fixed-charge structural bounds from public aggregate receipts."""
import json
import os
from fractions import Fraction
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study14" / "study14.py"))
require, counts = prior["require"], prior["counts"]
ROWS, KEYS = prior["LATEST"], prior["BUDGETS"]
# Study 14 follow-up, ascending budget. Calls, skips, total, top sum.
TOP = ((31, 3, 59412, 8934), (65, 11, 263953, 58004),
       (58, 8, 563476, 120379), (22, 6, 414249, 155585))
MOUNT = 73594 + 1223408
RATE = Fraction(MOUNT, 28)


def retained_floor(summary, omitted):
    """Bound any omitted subset by the largest k and then the kth charge."""
    n, k, total, top = counts(summary, 4)
    counts([omitted], 1)
    require(0 < k < n and omitted <= n and top <= total)
    require(total - top <= (n - k) * (top // k))
    if omitted == 0:
        return total
    if omitted < k:
        # Each remaining top call costs at least the rounded-up tail mean.
        tail_mean = (total - top + n - k - 1) // (n - k)
        return total - top + (k - omitted) * tail_mean
    return max(0, total - top - (omitted - k) * (top // k))


def audit(groups=TOP):
    allowance = prior["latest"]()["budget"]
    require(len(groups) == len(ROWS) and allowance == int(4 * RATE))
    retained = 0
    for group, row in zip(groups, ROWS):
        n, k, total, top = counts(group, 4)
        require((n, k, total) == (row[0], row[4], row[5]))
        retained += retained_floor(group, k)
    threshold = 1301090 - allowance
    saved = 1301090 - retained
    return dict(saved=saved, threshold=threshold, retained=retained,
                uniform=float(prior["uniform"](ROWS)), mounted_rate=float(RATE),
                optimistic_rate=float(Fraction(MOUNT + retained, 32)),
                verdict="arithmetic possibility" if saved >= threshold else "falsified")


def policies():
    """Retry all mounted parses in selected budgets, grant free oracle choice."""
    audit()
    for mask in range(1, 1 << len(KEYS)):
        selected = [i for i in range(len(KEYS)) if mask & (1 << i)]
        floor = max(sum(retained_floor(TOP[i], ROWS[i][0] - ROWS[i][2])
                        for i in selected),
                    sum(ROWS[i][5] for i in selected) - 53408)
        ceiling = min(4, sum(ROWS[i][3] for i in selected))
        yield dict(budgets=[KEYS[i] for i in selected],
                   retries=sum(ROWS[i][2] for i in selected), floor=floor,
                   needed=(floor * RATE.denominator + RATE.numerator - 1)
                   // RATE.numerator, available_at_most=ceiling)


def score(data):
    """Resolve the sole surviving budget from an independent aggregate join."""
    require(type(data) is dict and set(data) == {
        "frozen_176_once", "independent_join", "same_history", "parsed_6000"})
    for key in ("frozen_176_once", "independent_join", "same_history"):
        require(data[key] is True)
    both, text, mounted, neither = counts(data["parsed_6000"], 4)
    require(both + text + mounted + neither == 27)
    require(both + text == 2 and both + mounted == 3)
    rule = next(policies())
    require(rule["budgets"] == ["6000"] and rule["floor"] > RATE)
    require(TOP[0][2] <= 2 * RATE)
    return dict(gains=text, verdict="oracle affordable" if text == 2 else "falsified")


def from_ledger():
    try:
        path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
        return score(json.loads(path.read_text(encoding="utf-8"),
                                object_pairs_hook=prior["prior"]["unique"]))
    except (OSError, ValueError, RecursionError):
        return dict(verdict="open")


if __name__ == "__main__":
    print(audit())
    print([p for p in policies() if p["needed"] <= p["available_at_most"]])
    print(from_ledger())

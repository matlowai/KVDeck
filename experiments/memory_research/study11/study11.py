"""Aggregate structural checks and a blind paired regression gate."""
import json
import os
from fractions import Fraction
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study10" / "study10.py"))
require, counts = prior["require"], prior["counts"]


def persistence(shared, text_only, mounted_only, neither):
    """One row per issue with shared parses, giving pairs and two hit totals.

    Sole rows give pairs and hits. Neither counts pairs. Omitted issues
    are identifiable here because the frozen cohort has 58 distinct issues.
    """
    shared_n = text = mounted = 0
    differences = []
    for row in shared:
        n, a, b = counts(row, 3)
        require(n > 0 and max(a, b) <= n)
        shared_n += n
        text += a
        mounted += b
        differences.append(Fraction(a-b, n))
    t, x = counts(text_only, 2)
    m, y = counts(mounted_only, 2)
    counts([neither], 1)
    require(x <= t and y <= m and shared_n == len(differences))
    require((shared_n+t+m+neither, shared_n+t, shared_n+m, text+x, mounted+y)
            == (58, 36, 56, 7, 8))
    paired = Fraction(text-mounted, shared_n)
    equal = sum(differences) / len(differences)
    full, own, _ = prior["sensitivity"](58, (36, 7), (56, 8))
    return dict(full=full, own=own, paired=paired, equal=equal,
                omitted=t+m+neither, persists=min(paired, equal) > 0)


def select(base, text, mounted):
    """Switch from mounted first only for equal strict edit sizes."""
    group, arm = prior["classify"](base, text, mounted)
    if group == "equal":
        return "text"
    return "mounted" if group == "smaller" else arm


def structural(groups):
    """Reconcile the frozen cross-tab before replaying the alternative rule."""
    require(set(groups) == set(prior["GROUPS"]))
    rows = [counts(groups[k], 4) for k in prior["GROUPS"]]
    sizes = list(map(sum, rows))
    require((sum(sizes[:3]), *sizes[3:]) == prior["PARSES"])
    require(tuple(map(sum, zip(*rows))) == prior["TREES"])
    require(rows[3][0] == rows[3][2] == sum(rows[4][:2]) == sum(rows[5][:3]) == 0)
    baseline = sum(r[0]+r[2] for r in rows) + rows[3][1]
    row = groups["equal"]
    gains, losses = row[1:3]
    return dict(baseline=baseline, switches=sum(row), gains=gains,
                losses=losses, selected=baseline+gains-losses,
                supported=gains > 0 and losses == 0)


def blind(data):
    """Rows by tree outcome, columns by blind outcome, both in the order
    both, text alone, mounted alone, neither. Only complete suites count.
    """
    flags = {"same_frozen_equal_pairs", "independent_blind_scoring",
             "same_base_and_suite", "base_fails_reference_passes",
             "complete_isolated_runs"}
    require(type(data) is dict and set(data) == flags | {"outcomes"})
    require(all(data[k] is True for k in flags))
    rows = data["outcomes"]
    require(type(rows) is list and len(rows) == 4)
    require([sum(counts(row, 4)) for row in rows] == [7, 3, 1, 15])
    _, gains, losses, _ = map(sum, zip(*rows))
    return dict(gains=gains, losses=losses, hidden_losses=rows[0][2]+rows[3][2],
                supported=gains > 0 and losses == 0)


def from_ledger():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    if path.is_file():
        return blind(json.loads(path.read_text(encoding="utf-8"),
                                object_pairs_hook=prior["prior"]["unique"]))


if __name__ == "__main__":
    # Expand published frequencies only. No reconstruction of issue identities.
    print(persistence([(1, 1, 1)]*5 + [(1, 1, 0)]*2 + [(1, 0, 0)]*29,
                      (0, 0), (20, 3), 2))
    print(structural(dict(smaller=[1, 0, 0, 24], equal=[7, 3, 1, 15],
                          larger=[3, 0, 0, 15], text_only=[0, 0, 0, 2],
                          mounted_only=[0, 0, 7, 35], neither=[0, 0, 0, 8])))
    try:
        print(from_ledger() or "Blind evidence absent. Open.")
    except (ValueError, OSError):
        print("Blind evidence incompatible. Open.")

"""Offline audit of a frozen, conditional text retry policy."""
import json
import os
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study12" / "study12.py"))
counts, require, unique = prior["counts"], prior["require"], prior["unique"]

FLAGS = {"new_paired_issues_once", "matched_initial_cache", "same_mounted_candidate",
         "frozen_disjoint_suites", "isolated_blind_runs", "locked_before_holdout",
         "complete_attributable_costs", "same_following_task"}
PHASES = {"setup", "mounted", "retry", "following"}
STATES = ("reject", "fail", "pass")


def lane(data, n, retries):
    """Each phase reports calls, logical input, reused and fresh positions."""
    require(type(data) is dict and set(data) == PHASES | {"counter"})
    total = 0
    for phase in PHASES:
        calls, logical, reused, fresh = counts(data[phase], 4)
        require(logical == reused + fresh)
        require(logical >= calls and (calls > 0 or logical == 0))
        if phase == "retry":
            require(calls == retries)
        elif phase == "mounted":
            require(calls == n)
        else:
            require(calls >= n)
        total += fresh
    require(total == counts([data["counter"]], 1)[0])
    return total


def score(data):
    require(type(data) is dict and set(data) == FLAGS | {
        "issues", "controls", "rows", "baseline", "policy"})
    require(all(data[key] is True for key in FLAGS))
    n = counts([data["issues"]], 1)[0]
    require(n > 0)
    controls = data["controls"]
    require(type(controls) is list and len(controls) == 2)
    for suite in controls:
        require(tuple(counts(suite, 4)) == (n, 0, n, n))
    rows = data["rows"]
    require(type(rows) is list)
    seen = retries = switches = baseline = gains = losses = 0
    for row in rows:
        require(type(row) is list and len(row) == 6)
        size, mounted, text, switch, old, chosen = row
        require(type(size) is int and size > 0 and mounted in STATES)
        retry = mounted != "pass"
        require(text in STATES if retry else text == "absent")
        require(switch is (text == "pass"))
        require(type(old) is bool and type(chosen) is bool)
        require(mounted != "reject" or not old)
        require(switch or old == chosen)
        seen += size
        retries += size * retry
        switches += size * switch
        baseline += size * old
        gains += size * (chosen and not old)
        losses += size * (old and not chosen)
    require(seen == n)
    base = lane(data["baseline"], n, 0)
    policy = lane(data["policy"], n, retries)
    selected = baseline + gains - losses
    verdict = "open"
    if baseline:
        ok = gains > 0 and losses == 0 and policy * baseline <= base * selected
        verdict = "supported" if ok else "falsified"
    return dict(verdict=verdict, issues=n, retries=retries, switches=switches,
                mounted=baseline, selected=selected, gains=gains, losses=losses,
                baseline_fresh=base, policy_fresh=policy)


def audit(data):
    try:
        return score(data)
    except ValueError:
        return dict(verdict="open", reason="missing or inconsistent evidence")


def sensitivity():
    """Fixed tree proxy. Charge only the full-source subset of retries."""
    budget = prior["ceiling"](161, (18, 26), (14, 4, 12, 131),
                              (1274033, 67142, 1203169))["extra_budget"]
    full, skipped, fresh = 22, 6, 414249
    return dict(retries=161 - 26, full_retries=full - skipped, budget=budget,
                uniform_charge=fresh * (full - skipped) // full,
                minimum_skipped_charge=fresh - budget)


def from_ledger():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    try:
        return audit(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique))
    except (OSError, ValueError):
        return dict(verdict="open", reason="ledger unavailable or invalid")


if __name__ == "__main__":
    print(sensitivity())
    print(from_ledger())

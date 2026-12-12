"""Offline paired sequence audit. No inference or release decision."""
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study01" / "study01.py"))
require = prior["require"]
reverse = "C00 C01 anchor stable source0 D00 D01 source1 D10 C10".split()
canonical = "anchor stable source0 D00 D01 C00 C01 C10 source1 D10".split()
calls = "C00 C01 C10 D00 D01 D10".split()


def index(summary):
    require(isinstance(summary, dict) and isinstance(summary.get("rows"), list))
    return {r["phase"]: r for r in summary["rows"]}


def profile(summary, totals):
    rows = index(summary)
    cells = {}
    for arm in "CD":
        for revision in "01":
            key = arm + revision
            names = [n for n in calls if n.startswith(key)]
            charged = names.copy()
            if arm == "D":
                charged.append("source" + revision)
                if revision == "0":
                    charged.extend(n for n in ("anchor", "stable") if n in rows)
            cells[key] = dict(exact=sum(rows[n]["correct"] for n in names),
                              calls=len(names),
                              fresh=sum(rows[n]["fresh"] for n in charged),
                              generated=sum(rows[n]["generated"] for n in charged),
                              wall_ms=round(1000 * sum(rows[n]["wall_s"] for n in charged), 2))
    return dict(totals, cells=cells)


def paired(left, right):
    """Align by revision and repetition, independent of chronological order."""
    a, b = index(left), index(right)
    result = {}
    for n in calls:
        require(a[n]["logical"] == b[n]["logical"])
        result[n] = dict(same_usage=all(a[n][k] == b[n][k]
                                        for k in ("logical", "cached", "fresh")),
                         generation_delta=b[n]["generated"] - a[n]["generated"],
                         exact_delta=int(b[n]["correct"]) - int(a[n]["correct"]))
    return result


def controls(packed, split, *, matched):
    base = prior["compare"](packed, split, matched=matched)
    require(base["split"]["misses"] == ["D00", "D01"])
    require(base["split"]["changed"] == 257 and base["split"]["fresh"] == dict(C=0, D=783))
    return dict(packed=profile(packed, base["packed"]), split=profile(split, base["split"]),
                layout_pairs=paired(packed, split))


def audit(packed, split, candidate, *, verified):
    """Caller attests provenance across all three summaries, including warm policy."""
    require(isinstance(verified, dict))
    for field in ("revisions", "payloads", "question", "model", "greedy_seed",
                  "allowance", "warm_policy"):
        require(verified.get(field) is True)
    result = controls(packed, split, matched=True)
    rows = index(candidate)
    require(candidate["order"] == "CD")
    require([r["phase"] for r in candidate["rows"]] == reverse)
    # Only after validating actual chronology, reuse the prior row validator
    # on a temporary view in its expected order. Preserve the original receipt.
    view = dict(candidate, order="DC", rows=[rows[n] for n in canonical])
    totals = prior["measure"](view, True)
    before = index(split)
    require(all(rows[n]["logical"] == before[n]["logical"] for n in canonical))
    pairs = paired(split, candidate)
    recovery = all(pairs[n]["exact_delta"] == 1 for n in ("D00", "D01"))
    quality = not totals["misses"]
    changed = totals["changed"] < 449
    total = totals["fresh"]["D"] < 974
    return dict(result, candidate=profile(candidate, totals), order_pairs=pairs,
                recovery=recovery, quality=quality, changed_bound=changed,
                total_bound=total, prediction=recovery and quality and changed and total)


def from_ledger():
    """Optional three-summary bundle with independent provenance attestations."""
    import json
    import os

    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    with path.open(encoding="utf-8") as source:
        bundle = json.load(source)
    require(isinstance(bundle, dict))
    return audit(bundle.get("packed"), bundle.get("split"), bundle.get("candidate"),
                 verified=bundle.get("verified"))

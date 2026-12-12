"""Offline candidate screen. Supply an independent current plan and decoded receipts."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from fractions import Fraction
from statistics import median

_path = Path(__file__).resolve().parents[1] / "economics" / "economics.py"
_spec = spec_from_file_location("economics", _path)
economics = module_from_spec(_spec)
_spec.loader.exec_module(economics)

SUITES = {"FeatureBench-Lite", "SWE-bench subset", "long-context CodeBench"}
SAFETY = {"private_canary", "private_edit", "restart_restore", "stale_handle_refused",
          "unchanged_reuse", "dirty_preserved", "neighbor_preserved", "noop",
          "current_value_seen", "current_value_used", "handles_released"}
PARITY = {"ordered_bytes", "tokens", "roles", "positions", "template", "tools",
          "sampling", "model", "pi_loop", "cache_schedule", "canonical_prefill",
          "held_out", "equal_start", "complete_accounting"}
WORLD = {"after_generators", "after_edits", "after_load", "known_edit_restored",
         "return_home", "camera_reeds", "camera_multiple_crystals", "spawn_terrain",
         "keyboard", "target_hit", "place", "remove", "independent_mods",
         "blind_visual", "hidden_tests"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fields(row, keys):
    require(type(row) is dict and row.keys() == set(keys), "receipt fields")


def positive(n):
    require(type(n) is int and n > 0, "invalid measurement or pin")
    return n


def checks(row, keys):
    fields(row, keys)
    require(all(value is True for value in row.values()), "failed control")


def receipt(row, epoch, scope, keys):
    fields(row, {"epoch", "scope", "status"} | set(keys))
    require(positive(row["epoch"]) == epoch and row["scope"] == scope
            and row["status"] == "complete", "stale, misplaced or incomplete receipt")


def outcome(row, epoch, scope, budget):
    receipt(row, epoch, scope, {"seconds", "tokens", "round_cap", "cutoffs",
                                "fallbacks", "elapsed_ms", "verified", "world"})
    require(positive(row["seconds"]) == 900 and positive(row["tokens"]) == budget
            and row["round_cap"] is None and economics.capture.count(row["cutoffs"]) == 0
            and economics.capture.count(row["fallbacks"]) == 0, "incomparable run")
    require(positive(row["elapsed_ms"]) <= 900000, "over budget")
    fields(row["world"], WORLD)
    values = row["world"].values()
    require(all(type(v) is bool for v in values) and row["verified"] is all(values),
            "missing or contradictory verifier")
    return row["verified"]


def evaluate(plan, evidence):
    fields(plan, {"epoch", "versions", "tokens", "first", "replay_digest"})
    epoch = positive(plan["epoch"])
    budget = positive(plan["tokens"])
    require(budget >= 65536 and plan["first"] in ("BD", "DB"), "invalid plan")
    fields(plan["versions"], SUITES)
    fields(evidence, {"suites", "safety", "parity", "pairs"})
    fields(evidence["suites"], SUITES)
    for suite in sorted(SUITES):
        row = evidence["suites"][suite]
        receipt(row, epoch, suite, {"baseline", "candidate", "no_regression"})
        version = positive(plan["versions"][suite])
        require(positive(row["baseline"]) == positive(row["candidate"]) == version
                and row["no_regression"] is True, "benchmark mismatch or regression")
    safety = evidence["safety"]
    receipt(safety, epoch, "safety", SAFETY)
    checks({k: safety[k] for k in SAFETY}, SAFETY)
    parity = evidence["parity"]
    receipt(parity, epoch, "CD", {"checks", "C", "D", "manifest"})
    checks(parity["checks"], PARITY)
    require(economics.capture.digest(parity) == plan["replay_digest"], "wrong replay")
    economics.analyze(parity["C"], parity["D"], parity["manifest"])

    pairs = evidence["pairs"]
    require(type(pairs) is list and len(pairs) == 5, "need five pairs")
    totals = dict(B=0, D=0)
    times = dict(B=[], D=[])
    for index, pair in enumerate(pairs):
        scope = str(index + 1)
        receipt(pair, epoch, scope, {"order", "matched", "B", "D", "reviewed"})
        order = plan["first"][::-1] if index % 2 else plan["first"]
        require(pair["order"] == order and pair["matched"] is True,
                "unmatched pair or order")
        for arm in totals:
            totals[arm] += outcome(pair[arm], epoch, scope + arm, budget)
        regression = pair["B"]["verified"] and not pair["D"]["verified"]
        require(pair["reviewed"] is regression, "regression review mismatch")
        if all(pair[a]["verified"] for a in times):
            for arm in times:
                times[arm].append(Fraction(pair[arm]["elapsed_ms"]))
    medians = {a: median(t) if t else None for a, t in times.items()}
    reasons = []
    if totals["D"] < 4:
        reasons.append("below four")
    if totals["D"] < totals["B"]:
        reasons.append("behind pi")
    if not times["B"]:
        reasons.append("no common success")
    elif 10 * medians["D"] > 11 * medians["B"]:
        reasons.append("median too slow")
    return dict(ready=not reasons, reasons=reasons, successes=totals,
                common=len(times["B"]), median_ms=medians)


def screen(plan, evidence):
    """Only a complete screen can qualify. Never authorize release."""
    try:
        return evaluate(plan, evidence)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
        return dict(ready=False, reasons=["invalid or incomplete evidence"])

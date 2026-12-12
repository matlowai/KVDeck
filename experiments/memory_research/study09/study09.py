"""Aggregate-only recovery checks. All counts refer to pairs or calls."""
import json
import os
from pathlib import Path
from runpy import run_path

lab = Path(__file__).resolve().parents[1]
unique = run_path(str(lab / "study03" / "study03.py"))["unique"]
CLASSES = ("absent", "single", "leading_double", "other_multiple")


def require(condition):
    if not condition:
        raise ValueError("inconsistent or missing evidence")


def counts(values, size):
    require(type(values) in (list, tuple) and len(values) == size)
    require(all(type(x) is int and x >= 0 for x in values))
    return values


def fallback(parsed, trees):
    """Both, text only, mounted only, neither. Pick first parse, else alternate.

    Allocate exclusive tree matches to sole parses or common parses.
    Each remaining common slot may contain two nonmatching trees.
    """
    both, text, mounted, neither = counts(parsed, 4)
    common, left, right, _ = counts(trees, 4)
    require(sum(parsed) == sum(trees) > 0)
    available = common + left + right
    cases = []
    for x in range(min(text, left) + 1):
        for y in range(min(mounted, right) + 1):
            if common + left - x + right - y <= both:
                cases.append((common + right + x, common + left + y,
                              left - x, right - y))
    require(cases)
    result = dict(pairs=sum(parsed), parsed=sum(parsed)-neither,
                  available=available)
    for name, values in zip(("mounted_first", "text_first",
                             "missed_text", "missed_mounted"), zip(*cases)):
        result[name] = min(values), max(values)
    return result


def audit(data):
    """Check an independent aggregate export for the frozen header cohort.

    Each class gives calls, boundary parses, matching trees, neutral parses.
    All class members failed the unchanged header control. Attestations
    require external verification by the independent scorer.
    """
    require(type(data) is dict and set(data) == {
        "frozen_replay", "unchanged_outside_markers", "matched_boundary_only",
        "unique_visible_current_block", "neutral_swap_only", "text", "mounted"})
    require(all(data[k] is True for k in data if k not in ("text", "mounted")))
    report = {}
    margins = [0, 0, 0]
    for arm, baseline in (("text", [75, 43, 8, 11, 54, 9, 0]),
                          ("mounted", [75, 67, 12, 1, 68, 12, 3])):
        row = data[arm]
        require(type(row) is dict and set(row) == {
            "baseline", "envelopes", "unresolved", *CLASSES})
        require(counts(row["baseline"], 7) == baseline)
        total, strict, _, inserted, parsed, hits, later = baseline
        require(strict + inserted == parsed)
        env, unresolved = counts([row["envelopes"], row["unresolved"]], 2)
        markers = gains = matches = neutral = 0
        for key in CLASSES:
            n, gain, match, control = counts(row[key], 4)
            require(match <= gain <= n and control <= n)
            require(key == "leading_double" or gain == 0)
            markers += n
            gains += gain
            matches += match
            neutral += control
        require(parsed + later + markers + env + unresolved == total)
        margins = [a+b for a, b in zip(margins, (markers, env, unresolved))]
        report[arm] = dict(openings={k: row[k][0] for k in CLASSES},
                           rescued=gains, still_failed=total-parsed-gains,
                           preserved=parsed, lost=0, neutral=neutral,
                           tree_gain=matches, trees=hits+matches)
    require(margins == [13, 8, 4])
    net = report["text"]["rescued"] - report["mounted"]["rescued"]
    clean = not any(r["neutral"] for r in report.values())
    return dict(arms=report, net=net, clean=clean,
                below_floor=net < 6,
                feasible=clean and net + data["text"]["envelopes"] >= 14,
                measured_tie_or_better=clean and net >= 14)


def from_ledger():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    if not path.is_file():
        return None
    return audit(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique))


if __name__ == "__main__":
    print(fallback((69, 2, 42, 8), (11, 3, 8, 99)))
    try:
        evidence = from_ledger()
    except ValueError:
        print("Boundary evidence rejected or incompatible. Gate open.")
    else:
        print("Boundary evidence", evidence if evidence else "missing. Gate open.")

"""Frozen line selector and aggregate structural scoring diagnostics."""
import json
import os
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study09" / "study09.py"))
require, counts = prior["require"], prior["counts"]
PARSES = (69, 2, 42, 8)
TREES = (11, 3, 8, 99)
GROUPS = ("smaller", "equal", "larger", "text_only", "mounted_only", "neither")


def size(base, edit):
    """Complete file maps of bytes. Compare from base to result per path."""
    total = 0
    for path in base.keys() | edit.keys():
        before = base.get(path, b"").splitlines(keepends=True)
        after = edit.get(path, b"").splitlines(keepends=True)
        diff = SequenceMatcher(None, before, after, autojunk=False)
        total += sum(i2-i + j2-j for tag, i, i2, j, j2 in diff.get_opcodes()
                     if tag != "equal")
    return total


def classify(base, text, mounted):
    """None means no strict parse. Return group and selected arm."""
    if text is None:
        return ("neither", None) if mounted is None else ("mounted_only", "mounted")
    if mounted is None:
        return "text_only", "text"
    delta = size(base, text) - size(base, mounted)
    if delta < 0:
        return "smaller", "text"
    return ("equal" if delta == 0 else "larger"), "mounted"


def audit(data):
    """Independent aggregate with tree columns both, text, mounted, neither."""
    flags = {"independently_verified", "same_frozen_pairs_and_candidates",
             "used_classify_before_scoring", "sole_and_null_unchanged"}
    require(type(data) is dict and set(data) == flags | {"groups"})
    require(all(data[k] is True for k in flags))
    rows = data["groups"]
    require(type(rows) is dict and set(rows) == set(GROUPS))
    table = [counts(rows[k], 4) for k in GROUPS]
    totals = list(map(sum, table))
    require((sum(totals[:3]), *totals[3:]) == PARSES)
    require(tuple(map(sum, zip(*table))) == TREES)
    require(not any(table[3][i] for i in (0, 2)))
    require(not any(table[4][:2]) and not any(table[5][:3]))
    baseline = TREES[0] + TREES[2] + table[3][1]
    _, gains, losses, _ = table[0]
    return dict(pairs=sum(totals), switches=totals[0], gains=gains,
                losses=losses, baseline=baseline, selected=baseline+gains-losses,
                supported=gains > 0 and losses == 0)


def from_ledger():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    if not path.is_file():
        return None
    return audit(json.loads(path.read_text(encoding="utf-8"),
                            object_pairs_hook=prior["unique"]))


def sensitivity(n, text, mounted):
    """Return text minus mounted rates and interior failure-weight crossover."""
    counts([n], 1)
    p, a = counts(text, 2)
    q, b = counts(mounted, 2)
    require(a <= p <= n and b <= q <= n and n > 0)
    full = Fraction(a-b, n)
    conditional = crossing = None
    if p and q:
        conditional = Fraction(a, p) - Fraction(b, q)
        if full * conditional < 0:
            crossing = Fraction(a*q-b*p, b*(n-p)-a*(n-q))
    return full, conditional, crossing


if __name__ == "__main__":
    for sample in [(129, (77, 16), (119, 21)), (65, (37, 7), (57, 11)),
                   (58, (36, 7), (56, 8)), (7, (4, 2), (7, 2))]:
        print(sample, sensitivity(*sample))
    try:
        print(from_ledger() or "Missing size evidence. Open.")
    except (ValueError, OSError):
        print("Invalid or incompatible size evidence. Open.")

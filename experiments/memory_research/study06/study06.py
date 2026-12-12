"""Read-only checks for paired structural scores and rejected chat generation."""
import json
import os
from collections import Counter
from pathlib import Path
from runpy import run_path

lab = Path(__file__).resolve().parents[1]
previous = run_path(str(lab / "study05" / "study05.py"))
require = previous["require"]
ARMS = ("text", "mounted")


def overlap(parsed, reference):
    """Tables ordered both, text only, mounted only, neither. Reference implies parse."""
    for table in (parsed, reference):
        require(len(table) == 4 and all(type(n) is int and n >= 0 for n in table))
    require(sum(parsed) == sum(reference) > 0)
    both, text, mounted, _ = parsed
    common, left, right, _ = reference
    # Allocate exclusive reference hits to exclusive parses or shared parses.
    feasible = [(y, both - common - (left-x) - (right-y))
                for x in range(min(text, left)+1)
                for y in range(min(mounted, right)+1)
                if common + left-x + right-y <= both]
    require(feasible)
    return tuple((min(values), max(values)) for values in zip(*feasible))


def stage(flags):
    """Ordered strict checkpoints. Null means unavailable or never reached."""
    require(type(flags) is list and len(flags) == 5)
    decoded, current, full, visible, resolved = flags
    for value in (decoded, current, resolved):
        require(value is None or type(value) is bool)
    for value in (full, visible):
        require(value is None or (type(value) is int and value >= 0))
    if full is not None and visible is not None:
        require(visible <= full)
    for i, (value, reason) in enumerate(zip(flags, (
            "format", "stale", "source", "visibility", "resolution"))):
        if value != 1:
            require(all(rest is None for rest in flags[i+1:]))
            return "unknown" if value is None else reason
    return "later"


def audit(frozen, rows, totals):
    """Anonymous pair slots in text, mounted order.
    Frozen cells hold strict application and generation. Rows repeat both,
    adding checkpoints and an independent first-failure label. Totals per
    arm give chat generation, rejection count and rejected generation.
    """
    require(type(frozen) is dict and frozen and type(rows) is dict
            and frozen.keys() == rows.keys() and type(totals) is dict
            and set(totals) == set(ARMS))
    pairs = {}
    counts = {arm: Counter() for arm in ARMS}
    tokens = {arm: Counter() for arm in ARMS}
    for slot, baseline in frozen.items():
        pair = rows[slot]
        require(all(type(p) is list and len(p) == 2 for p in (baseline, pair)))
        pairs[slot] = {}
        for arm, old, new in zip(ARMS, baseline, pair):
            require(type(old) is list and len(old) == 2 and type(new) is list
                    and len(new) == 4 and new[:2] == old)
            applied, gen, flags, independent = new
            require(type(old[0]) is type(applied) is bool
                    and type(old[1]) is type(gen) is int and gen >= 0)
            if applied:
                require(flags is None)
                label = "applied"
            else:
                label = stage(flags)
            require(label == independent)
            pairs[slot][arm] = (label, gen)
            counts[arm][label] += 1
            tokens[arm][label] += gen
    rejected = late = missing = 0
    for arm in ARMS:
        expected = totals[arm]
        require(type(expected) is list and all(type(n) is int for n in expected))
        chat = sum(tokens[arm].values())
        cost = chat - tokens[arm]["applied"]
        require(expected == [chat, len(frozen)-counts[arm]["applied"], cost])
        rejected += cost
        late += tokens[arm]["later"]
        missing += counts[arm]["unknown"]
    return dict(pairs=pairs, calls=counts, generation=tokens, rejected=rejected,
                later=late, meets_half=None if missing or not rejected else 2*late >= rejected)


def from_ledger():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    data = json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=previous["prior"]["unique"])
    require(type(data) is dict and all(data.get(k) is True for k in (
        "closed_pairs_verified", "frozen_parser_scores_and_revisions",
        "single_search_and_render_verified", "independent_stages_verified",
        "chat_totals_verified")))
    return audit(data.get("frozen"), data.get("rows"), data.get("totals"))

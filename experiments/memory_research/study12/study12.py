"""Offline selection audit. Only aggregated, independently joined scores."""
import json
import os
from pathlib import Path
from runpy import run_path

lab = Path(__file__).resolve().parents[1]
previous = run_path(str(lab / "study11" / "study11.py"))
counts, require = previous["counts"], previous["require"]
unique = previous["prior"]["prior"]["unique"]

# Each axis uses both, text only, mounted only, neither.
STRATA = (7, 3, 1, 15)
FLAGS = {"independent_isolated_scoring", "exact_frozen_pairs_once",
         "same_candidates_and_base", "disjoint_suites_frozen_before_unblinding",
         "selection_locked_before_holdout_and_tree_scores",
         "complete_paired_runs", "other_95_unchanged"}


def screen(receipt):
    """Cross tree outcome with first and second suite outcomes, in order."""
    require(type(receipt) is dict and set(receipt) == FLAGS | {"controls", "cube"})
    require(all(receipt[key] is True for key in FLAGS))
    controls = receipt["controls"]
    require(type(controls) is list and len(controls) == 2)
    for row in controls:
        # Completed base runs, base passes, completed reference runs, reference passes
        require(tuple(counts(row, 4)) == (26, 0, 26, 26))
    cube = receipt["cube"]
    require(type(cube) is list and len(cube) == 4)
    switched = []
    baseline = 0
    for block, expected in zip(cube, STRATA):
        require(type(block) is list and len(block) == 4)
        require(sum(sum(counts(row, 4)) for row in block) == expected)
        baseline += sum(row[0] + row[2] for row in block)
        switched.append(block[1])
    gains = sum(row[1] for row in switched)
    losses = [row[2] for row in switched]
    return dict(switches=sum(map(sum, switched)), mounted=baseline,
                selected=baseline + gains - sum(losses), gains=gains,
                losses_by_tree=losses, supported=gains > 0 and not any(losses))


def ceiling(pairs, hits, joint, fresh):
    """Fixed accounting, free perfect selector. Fresh includes mounted setup."""
    text, mounted = counts(hits, 2)
    both, extra, right, neither = counts(joint, 4)
    chat, mount, setup = counts(fresh, 3)
    require(sum(joint) == counts([pairs], 1)[0])
    require((both + extra, both + right) == (text, mounted))
    cost = mount + setup
    require(cost > 0 and mounted > 0)
    limit = cost * extra // mounted
    return dict(best_hits=mounted + extra, extra_budget=limit,
                required_hits=((cost + chat) * mounted + cost - 1) // cost,
                competitive=chat <= limit)


def from_ledger():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    return screen(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique))


if __name__ == "__main__":
    print(ceiling(157, (18, 26), (14, 4, 12, 127), (1266923, 65815, 1197469)))
    try:
        print(from_ledger())
    except (OSError, ValueError):
        print("Missing or incompatible paired evidence. Screen open.")

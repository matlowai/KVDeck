"""Select caller inputs before deciding whether to return a staged edit."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from typing import NamedTuple

path = Path(__file__).resolve().parents[1] / "study35" / "study35.py"
spec = spec_from_file_location("previous", path)
prior = module_from_spec(spec)
spec.loader.exec_module(prior)

# Each entry freezes scores and the expected requested and unchanged indices.
LEFT = ((3, 2), 0, 0)
RIGHT = ((2, 3), 1, 1)
PAIR = ((2, 2), 0, 1)
LOW = ((2, 2, 4), 2, 2)
HIGH = ((4, 1, 1), 0, 0)
ALL = ((3, 3, 3), 0, 2)
SPLIT = ((4, 1, 4), 0, 2)
TAIL = ((1, 4, 4), 1, 2)
POOLS = {
    "original": ((LEFT, PAIR), (RIGHT, PAIR)),
    "held_out": ((LOW, HIGH, ALL, TAIL), (HIGH, SPLIT, ALL)),
    "absent": ((LEFT, LOW), (RIGHT, HIGH)),
    "partial": ((PAIR, LEFT), (HIGH, LOW)),
}


class Decision(NamedTuple):
    status: str
    published: object
    selection_calls: int
    staged_calls: int


def winner(data, name, scores):
    if len(scores) == 2:
        return prior.choose(data, name, scores)
    policy = dict(part.split("=") for part in data.decode().split("|"))[name]
    if policy not in ("first", "last"):
        raise ValueError("invalid policy")
    best = max(scores)
    ties = [i for i, score in enumerate(scores) if score == best]
    return ties[0] if policy == "first" else ties[-1]


def select(data, name, pool):
    fields = dict(part.split("=") for part in data.decode().split("|"))
    if set(fields) != set(prior.NAMES) or data.count(b"|") != 1:
        raise ValueError("invalid settings")
    fields[name] = {"last": "first", "first": "last"}[fields[name]]
    reverse = "|".join(k + "=" + v for k, v in fields.items()).encode()
    for index, entry in enumerate(pool):
        scores = entry[0]
        if winner(data, name, scores) != winner(reverse, name, scores):
            return index, 2 * (index + 1)
    return None, 2 * len(pool)


def verify(source, revision, request, wanted, pools, adaptive=True):
    staged = prior.address.guarded(source, revision, [request])
    other, = set(prior.NAMES) - {wanted}
    requested, unchanged = pools
    checks = []
    calls = 0
    covered = True
    for column, (name, pool) in enumerate(
            ((wanted, requested), (other, unchanged)), 1):
        if adaptive:
            index, cost = select(source.data, name, pool)
            calls += cost
        else:
            index = 0 if pool else None
        if index is None:
            covered = False
            if not pool:
                continue
            index = 0  # Keep staged work matched even on unresolved trials.
        entry = pool[index]
        checks.append(winner(staged.data, name, entry[0]) == entry[column])
    if not covered:
        return Decision("unresolved", None, calls, len(checks))
    if not all(checks):
        return Decision("reject", None, calls, len(checks))
    return Decision("publish", staged, calls, len(checks))


def experiment():
    results = {}
    for label, pools in POOLS.items():
        results[label] = {}
        for arm in ("first", "adaptive"):
            counts = Counter()
            for good, source, exact, probes, request in prior.pairs(True, True):
                result = verify(source, 1, request, probes[0].name, pools,
                                arm == "adaptive")
                counts["selection"] += result.selection_calls
                counts["staged"] += result.staged_calls
                outcome = result.status
                if outcome == "publish":
                    outcome = "exact" if result.published == exact else "wrong"
                counts[("good_" if good else "bad_") + outcome] += 1
            results[label][arm] = dict(counts)
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

"""Compare decision order on shared, private in-memory edit checks."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from typing import NamedTuple

path = Path(__file__).resolve().parents[1] / "study36" / "study36.py"
spec = spec_from_file_location("selection", path)
selection = module_from_spec(spec)
spec.loader.exec_module(selection)
writer = selection.prior

# Literal file oracles in requested-field order, independent of the writer.
FILES = (
    (b"jobs=last|routes=last", b"jobs=first|routes=last", b"jobs=last|routes=first"),
    (b"routes=last|jobs=last", b"routes=last|jobs=first", b"routes=first|jobs=last"),
)
# Expected indices for requested and neighboring callers respectively.
EXPECTED = {
    (3, 2): (0, 0), (2, 3): (1, 1), (2, 2): (0, 1),
    (2, 2, 4): (2, 2), (4, 1, 1): (0, 0), (3, 3, 3): (0, 2),
    (4, 1, 4): (0, 2), (1, 4, 4): (1, 2),
}
POOLS = dict(selection.POOLS, mirror=selection.POOLS["partial"][::-1])


class Checks(NamedTuple):
    covered: tuple
    matches: tuple
    selection_calls: int


def cases():
    for data, jobs, routes in FILES:
        source = writer.Source(1, data)
        changes = {}
        for index, field in enumerate(data.split(b"|")):
            name = field.split(b"=")[0].decode()
            start = data.index(field) + len(field) - 4
            changes[name] = (writer.address.Target(index, 0),
                             writer.Edit(start, start + 4, b"last", b"first"))
        for wanted, goal in (("jobs", jobs), ("routes", routes)):
            other = "routes" if wanted == "jobs" else "jobs"
            requested, neighbor = changes[wanted], changes[other]
            noop = requested[0], requested[1]._replace(new=b"last")
            for kind, batch in (("correct", [requested]), ("wrong_field", [neighbor]),
                                ("unchanged", [noop]), ("both", [requested, neighbor])):
                yield kind, source, wanted, batch, writer.Source(2, goal)


def observe(source, staged, wanted, pools):
    other, = set(writer.NAMES) - {wanted}
    requested, neighbor = pools
    covered, matches = [], []
    calls = 0
    for role, (name, pool) in enumerate(((wanted, requested), (other, neighbor))):
        if not pool:
            raise ValueError("two nonempty pools required for matched work")
        index, cost = selection.select(source.data, name, pool)
        calls += cost
        covered.append(index is not None)
        scores = pool[0 if index is None else index][0]
        actual = selection.winner(staged.data, name, scores)
        matches.append(actual == EXPECTED[scores][role])
    return Checks(tuple(covered), tuple(matches), calls)


def decide(staged, checks, mismatch_first):
    if len(checks.covered) != 2 or len(checks.matches) != 2:
        raise ValueError("missing caller")
    complete = all(checks.covered)
    if (mismatch_first or complete) and not all(checks.matches):
        return "reject", None
    if not complete:
        return "unresolved", None
    return "publish", staged


def experiment():
    report = {}
    for label, pools in POOLS.items():
        counts = Counter()
        for kind, source, wanted, batch, exact in cases():
            staged = writer.address.guarded(source, 1, batch)
            checks = observe(source, staged, wanted, pools)
            counts["selection"] += checks.selection_calls
            counts["staged"] += len(checks.matches)
            quality = "good" if staged == exact else "wrong"
            for arm in ("coverage", "mismatch"):
                status, returned = decide(staged, checks, arm == "mismatch")
                counts["_".join((arm, quality, status))] += 1
                if returned is not None and returned != exact:
                    counts[arm + "_wrong_return"] += 1
        report[label] = dict(counts)
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

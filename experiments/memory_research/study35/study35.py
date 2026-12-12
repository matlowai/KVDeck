"""Stage a tie policy edit and observe two independent uses before returning it."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path
from typing import NamedTuple

path = Path(__file__).resolve().parents[1] / "study34" / "study34.py"
spec = spec_from_file_location("address", path)
address = module_from_spec(spec)
spec.loader.exec_module(address)
Source = address.prior.Source
Edit = address.prior.Edit
NAMES = ("jobs", "routes")
ARMS = {"agreement": 0, "requested": 1, "both": 2}


class Probe(NamedTuple):
    name: str
    scores: tuple
    expected: int


def choose(data, name, scores):
    """Return the winning index. Only equal scores consult the tie policy."""
    fields = data.decode().split("|")
    policies = dict(field.split("=") for field in fields)
    if (len(fields) != 2 or set(policies) != set(NAMES)
            or not set(policies.values()) <= {"first", "last"}):
        raise ValueError("invalid settings")
    if scores[0] == scores[1]:
        return int(policies[name] == "last")
    return int(scores[1] > scores[0])


def publish(source, revision, request, probes, arm="both"):
    if arm not in ARMS or len(probes) != 2 or {p.name for p in probes} != set(NAMES):
        raise ValueError("invalid check")
    staged = address.guarded(source, revision, [request])
    for probe in probes[:ARMS[arm]]:
        if choose(staged.data, probe.name, probe.scores) != probe.expected:
            raise ValueError("caller mismatch")
    return staged


def pairs(masked, neighbor_masked=False):
    for order, wanted in product((NAMES, NAMES[::-1]), NAMES):
        other = next(name for name in NAMES if name != wanted)
        source = Source(1, "|".join(name + "=last" for name in order).encode())
        exact = Source(2, source.data.replace((wanted + "=last").encode(),
                                              (wanted + "=first").encode()))
        probes = (Probe(wanted, (3, 2) if masked else (2, 2), 0),
                  Probe(other, (2, 3) if neighbor_masked else (2, 2), 1))
        for selected in (wanted, other):
            field = address.Target(order.index(selected), 0)
            start = source.data.index((selected + "=").encode()) + len(selected) + 1
            request = field, Edit(start, start + 4, b"last", b"first")
            yield selected == wanted, source, exact, probes, request


def experiment():
    results = {}
    for label, masked, neighbor in (("visible", False, False),
                                    ("masked", True, False),
                                    ("stress", True, True)):
        counts = Counter()
        for correct, source, exact, probes, request in pairs(masked, neighbor):
            for arm in ARMS:
                try:
                    result = publish(source, 1, request, probes, arm)
                except ValueError:
                    outcome = "false_stop" if correct else "stop"
                else:
                    outcome = "exact" if result == exact else "wrong"
                counts[arm + "_" + outcome] += 1
        results[label] = dict(counts)
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

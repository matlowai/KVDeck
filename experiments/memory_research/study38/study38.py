"""Paired offline test of a revision-bound change requirement."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from typing import NamedTuple

path = Path(__file__).resolve().parents[1] / "study37" / "study37.py"
spec = spec_from_file_location("baseline", path)
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
writer = prior.writer


def fields(data):
    parts = data.split(b"|")
    if len(parts) != len(writer.NAMES):
        raise ValueError("unexpected field count")
    values = {}
    for part in parts:
        key, value = part.split(b"=")
        name = key.decode("ascii")
        if name not in writer.NAMES or name in values or not value:
            raise ValueError("invalid field")
        values[name] = value
    return values


class Contract(NamedTuple):
    parent: object
    required: str
    protected: str
    original: tuple


def bind(parent, wanted):
    values = fields(parent.data)
    if wanted not in values:
        raise ValueError("unknown request")
    other, = values.keys() - {wanted}
    return Contract(parent, wanted, other, (values[wanted], values[other]))


def permits(contract, staged):
    values = fields(staged.data)
    old, protected = contract.original
    return (staged.revision == contract.parent.revision + 1
            and values[contract.required] != old
            and values[contract.protected] == protected)


def compare(contract, current, batch, pools):
    if current != contract.parent:
        raise ValueError("stale contract")
    staged = writer.address.guarded(current, contract.parent.revision, batch)
    checks = prior.observe(current, staged, contract.required, pools)
    control = prior.decide(staged, checks, True)
    treatment = control if permits(contract, staged) else ("reject", None)
    # Logical parser inputs, one full parent and candidate per trial.
    return staged, checks, control, treatment, len(current.data) + len(staged.data)


def trials():
    for label, pools in prior.POOLS.items():
        for kind, parent, wanted, batch, exact in prior.cases():
            contract = bind(parent, wanted)
            yield label, kind, exact, compare(contract, parent, batch, pools)


def experiment():
    report = {}
    for label, kind, exact, result in trials():
        staged, checks, control, treatment, size = result
        counts = report.setdefault(label, Counter())
        counts["extra_bytes"] += size
        quality = "correct" if staged == exact else "wrong"
        counts["_".join((quality, control[0], treatment[0]))] += 1
        if all(checks.covered) and control != treatment:
            counts["full_changed"] += 1
        for arm, (status, returned) in zip(("control", "contract"), (control, treatment)):
            if returned is not None and (not all(checks.covered) or returned != exact):
                counts[arm + "_unsafe"] += 1
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

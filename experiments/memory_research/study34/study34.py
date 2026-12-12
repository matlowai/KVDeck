"""Check independent target selection before a pinned UTF-8 write."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path
from typing import NamedTuple

path = Path(__file__).resolve().parents[1] / "study33" / "study33.py"
spec = spec_from_file_location("prior_writer", path)
prior = module_from_spec(spec)
spec.loader.exec_module(prior)


class Target(NamedTuple):
    field: int
    occurrence: int


def resolve(data, target, old):
    """Count zero-based matches within one pipe-delimited field, overlaps included."""
    fields = data.split(b"|")
    field, occurrence = target
    if (type(field) is not int or not 0 <= field < len(fields)
            or type(occurrence) is not int or occurrence < 0 or not old):
        raise ValueError("invalid target")
    pos = -1
    for _ in range(occurrence + 1):
        pos = fields[field].find(old, pos + 1)
        if pos < 0:
            raise ValueError("missing occurrence")
    start = sum(len(value) + 1 for value in fields[:field]) + pos
    return start, start + len(old)


def guarded(source, revision, requests):
    edits = []
    for target, edit in requests:
        if resolve(source.data, target, edit.old) != (edit.start, edit.end):
            raise ValueError("addresses disagree")
        edits.append(edit)
    return prior.apply(source, revision, edits)


def fixtures():
    # Freeze the intended position and complete reader oracle before encoding.
    for prefix, field, index in product(("a", "é", "🌱"), (1, 2), (0, 3)):
        target = Target(field, index)
        values = (prefix, "tttttt", "tttttt")
        expected = list(values)
        expected[field] = "t" * index + "!" + "t" * (5 - index)
        text = "|".join(values)
        char = len("|".join(values[:field])) + 1 + index
        byte = len(text[:char].encode())
        source = prior.Source(1, text.encode())
        label = "equal" if byte == char else "divergent"
        for kind, start in (("correct", byte), (label, char)):
            edit = prior.Edit(start, start + 1, b"t", b"!")
            yield kind, source, target, edit, expected


def experiment():
    counts = Counter()
    for kind, source, target, edit, expected in fixtures():
        exact = prior.Source(2, "|".join(expected).encode())
        for arm in ("baseline", "guarded"):
            try:
                if arm == "baseline":
                    result = prior.apply(source, 1, [edit])
                else:
                    result = guarded(source, 1, [(target, edit)])
            except ValueError:
                outcome = "refused"
            else:
                seen = result.data.decode().split("|")
                outcome = "correct" if result == exact and seen == expected else "silent"
            counts[f"{kind}_{arm}_{outcome}"] += 1
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))

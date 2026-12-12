"""Single-writer crash model. Only immutable images survive a cut."""
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

prior = run_path(str(Path(__file__).resolve().parents[1] / "study16" / "study16.py"))
canonical, edit = prior["canonical"], prior["edit"]
PHASES = ["bytes", "states", "caller", "root", "ack"]
STEPS = (
    (6, b"", b"2", b"12"),
    (5, b"1", b"3", b"32"),
    (6, b"2", b"", b"3"),
    (5, b"3", b"3", b"3"),
    (5, b"3", b"1", b"1"),
    (5, b"", b"0", b"01"),
)


class Image(NamedTuple):
    head: int
    slots: tuple


def reopen(image):
    root = image.slots[image.head]
    if root.states is None or root.caller is None:
        raise ValueError("incomplete slot")
    tokens = prior["tokenize"](root.source)
    if (root.neighbor != b"constant" or len(tokens) != len(root.states)
            or any(history != tokens[:i] for i, history in enumerate(root.states, 1))
            or root.caller != prior["dependent"](root.states)):
        raise ValueError("mixed slot")
    return root


def publish(image, parent, start, old, new, granular=False):
    base = reopen(image)
    candidate, work = edit(base, parent, start, old, new)
    slots = image.slots
    if work:
        if granular:
            for size in range(1, len(candidate.source)):
                partial = candidate._replace(source=candidate.source[:size],
                                             states=None, caller=None)
                yield "partial bytes", Image(image.head, slots + (partial,)), work
        for phase, record in (
            ("bytes", candidate._replace(states=None, caller=None)),
            ("states", candidate._replace(caller=None)),
            ("caller", candidate),
        ):
            if granular and phase == "states":
                for size in range(1, len(candidate.states)):
                    partial = record._replace(states=candidate.states[:size])
                    yield "partial states", Image(image.head, slots + (partial,)), work
            yield phase, Image(image.head, slots + (record,)), work
        image = Image(len(slots), slots + (candidate,))
        yield "root", image, work
    yield "ack", image, work


def double(image, parent):
    reader = reopen(image)
    return publish(image, parent, 5, reader.source[5:-4],
                   str(reader.caller[1]).encode())


def check(condition):
    if not condition:
        raise AssertionError("recovery gate failed")


def partial_cuts():
    """Stop within staging and try both normal and premature publication."""
    image = Image(0, (canonical(b"rate=1;end"),))
    counts = {"partial bytes": 0, "partial states": 0}
    staged = dependent = 0
    digits = b"1"
    revision = 0
    for start, old, new, target in STEPS:
        for phase, snapshot, work in publish(image, revision, start, old, new, True):
            if phase == "ack":
                image = snapshot
            if phase not in counts:
                continue
            counts[phase] += 1
            check(reopen(snapshot) == canonical(b"rate=" + digits + b";end", revision))
            staged += work
            _, final, cost = list(double(snapshot, revision))[-1]
            dependent += cost
            expected = str(2 * int(digits)).encode()
            check(reopen(final) == canonical(b"rate=" + expected + b";end", revision + 1))
            try:
                reopen(snapshot._replace(head=len(snapshot.slots) - 1))
            except ValueError:
                continue
            raise AssertionError("partial slot accepted")
        revision += int(target != digits)
        digits = target
    return dict(counts, staged=staged, dependent=dependent)


def experiment():
    image = Image(0, (canonical(b"rate=1;end"),))
    digits, revision = b"1", 0
    cuts = mixed = masked = lost_ack_retries = 0
    first = second = full = abandoned = 0
    for start, old, new, target in STEPS:
        before = reopen(image)
        changed = target != digits
        events = list(publish(image, revision, start, old, new))
        phases = PHASES if changed else ["ack"]
        check([event[0] for event in events] == phases)
        for phase, snapshot, work in events:
            committed = phase in ("root", "ack")
            value = target if committed else digits
            version = revision + int(committed and changed)
            reader = reopen(snapshot)
            check(reader == canonical(b"rate=" + value + b";end", version))
            answer = str(2 * int(value)).encode()
            expected = canonical(b"rate=" + answer + b";end", version + 1)
            writes = list(double(snapshot, reader.revision))
            check([row[0] for row in writes] == PHASES)
            for point, recovery, _ in writes:
                check(reopen(recovery) == (expected if point in ("root", "ack") else reader))
            _, final, cost = writes[-1]
            try:
                list(double(final, version))
            except ValueError as error:
                check(str(error) == "stale parent")
            else:
                raise AssertionError("accepted stale write")
            # A retry that refreshes its parent loses the original intent.
            retry = list(double(writes[-2][1], version + 1))[-1][1]
            lost_ack_retries += reopen(retry).source != expected.source
            cuts += 1
            first += work
            abandoned += work if not committed else 0
            second += cost
            full += (len(reader.states) if changed else 0) + len(expected.states)
        image = events[-1][1]
        if changed:
            current = reopen(image)
            bad = current._replace(states=before.states, caller=before.caller)
            masked += bad.caller[1] == current.caller[1]
            try:
                reopen(Image(image.head, image.slots[:-1] + (bad,)))
            except ValueError:
                mixed += 1
            else:
                raise AssertionError("mixed revision escaped")
        revision += int(changed)
        digits = target
    return dict(cuts=cuts, mixed_rejected=mixed, masked=masked,
                first=first, abandoned=abandoned, second=second, full=full,
                blind_retry_errors=lost_ack_retries)


if __name__ == "__main__":
    # Optional historical evidence stays separate from the synthetic gate.
    print(json.dumps(dict(simulation=experiment(), partial=partial_cuts(),
                          historical_join=prior["review"]()["ledger"]["verdict"]),
                     sort_keys=True))

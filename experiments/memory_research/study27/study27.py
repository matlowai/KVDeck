"""Single-event recovery with an independently serialized client slot."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

p = run_path(str(Path(__file__).resolve().parents[1] / "study26" / "study26.py"))
pack, check = p["pack"], p["check"]


def digest(value):
    return sha256(pack(value)).hexdigest()


def fingerprint(cut):
    return digest([cut.number, cut.image.decode(), cut.log.decode()])


class Server(NamedTuple):
    cut: tuple
    receipt: bytes
    parent: str


def encode(fields):
    return pack([fields, digest(fields)])


def capture(path, cuts):
    """Persist one client slot before exposing each completed event."""
    previous = digest([])
    for event, (cut, _, receipt, _, reply) in zip(p["schedule"](), cuts, strict=True):
        current = fingerprint(cut)
        slot = encode([cut.number, previous, [path, event], current, reply])
        yield Server(cut, receipt, previous), slot
        previous = current


def restart(server, revision, slot):
    """Return a replacement server, reply and number of executed events."""
    if not isinstance(slot, bytes):
        return None
    try:
        fields, checksum = json.loads(slot)
        number, parent, (path, event), current, answer = fields
        if (checksum != digest(fields) or type(number) is not int
                or path not in p["s"]["paths"]
                or not 1 <= number <= len(tuple(p["schedule"]()))
                or pack(event) != pack(tuple(p["schedule"]())[number - 1])):
            return None
        reply = None if answer is None else tuple(answer)
    except (ValueError, TypeError):
        return None

    cut = server.cut
    state = p["recover"](cut, revision, server.receipt)
    if state is None:
        return None
    if cut.number == number:
        if server.parent == parent and fingerprint(cut) == current:
            return server, reply, 0
        return None
    if cut.number + 1 != number or fingerprint(cut) != parent:
        return None
    # The independent revision gate rules out replaying a missing commit.
    (root, queue), actual = p["step"](path, state, event)
    image = p["codec"]["snapshot"](root, queue)
    repaired = p["Cut"](number, image, cut.log)
    if actual != reply or fingerprint(repaired) != current:
        return None
    receipt = p["seal"](repaired)
    if p["recover"](repaired, revision, receipt) != (root, queue):
        return None
    return Server(repaired, receipt, parent), actual, 1


def verify(path, cuts, index, expected, result, executions):
    _, rev, _, _, reply = cuts[index]
    check(result == (expected, reply, executions), "event or reply")
    server = result[0]
    state = p["recover"](server.cut, rev, server.receipt)
    p["replay"](path, cuts, index, state)


def experiment():
    totals = Counter()
    for path in p["s"]["paths"]:
        cuts = p["journal"](path)
        saved = list(capture(path, cuts))
        for i, (server, slot) in enumerate(saved):
            _, rev, _, expected, _ = cuts[i]
            totals["client_writes"] += 1
            verify(path, cuts, i, server, restart(server, rev, slot), 0)
            totals["intact"] += 1
            if not i:
                continue
            old, stale = saved[i - 1]
            if cuts[i - 1][1] != rev:
                check(restart(old, rev, slot) is None, "missing commit")
                totals["commit_stops"] += 1
                continue

            admitted = p["recover"](old.cut, rev, old.receipt)
            check(admitted == cuts[i - 1][3] and admitted != expected, "joint loss")
            totals["silent_control"] += 1
            result = restart(old, rev, slot)
            verify(path, cuts, i, server, result, 1)
            totals["repaired"] += 1
            totals[json.loads(slot)[0][2][1][0]] += 1
            check(restart(result[0], rev, slot) == (server, result[1], 0), "retry")
            totals["retry"] += 1

            fields = json.loads(slot)[0]
            fields[1] = fingerprint(server.cut)
            wrong = encode(fields)
            for source in (old, server):
                check(restart(source, rev, wrong) is None, "wrong parent")
                totals["parent_stops"] += 1
            check(restart(old, rev, None) is None, "missing slot")
            totals["missing_stops"] += 1
            check(restart(old, rev, stale) == (old, cuts[i - 1][4], 0), "shared loss")
            totals["shared_silent"] += 1
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))

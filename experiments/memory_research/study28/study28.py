"""Ordered atomic writes and independent event counts in a serial simulation."""
from collections import Counter
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

out = run_path(str(Path(__file__).resolve().parents[1] / "study27" / "study27.py"))
p = out["p"]
check, pack = p["check"], p["pack"]
events = tuple(p["schedule"]())


class Disk(NamedTuple):
    server: tuple
    slot: bytes
    revision: bytes
    count: int


def empty():
    image = p["codec"]["snapshot"](p["s"]["initial"](), [])
    cut = p["Cut"](0, image, pack([]))
    return Disk(out["Server"](cut, p["seal"](cut), ""), b"", b"0", 0)


def admit(disk):
    server, slot, revision, count = disk
    if type(count) is not int or server.cut.number != count:
        return None
    result = out["restart"](server, revision, slot)
    return result if result and result[2] == 0 else None


def prepare(disk, path, number):
    server = disk.server
    cut = server.cut
    state = p["recover"](cut, disk.revision, server.receipt)
    check(state is not None, "invalid predecessor")
    before = state[0].data
    event = events[number - 1]
    (root, queue), reply = p["step"](path, state, event)
    rows = json.loads(cut.log)
    revision = disk.revision
    if root.data.revision != before.revision:
        point = p["full"]["point"]
        revision = p["prior"]["advance"](revision, root.data.revision)
        rows.append([root.data.revision, point(before), point(root.data)])
    new = p["Cut"](number, p["codec"]["snapshot"](root, queue), pack(rows))
    parent = out["fingerprint"](cut) if cut.number else out["digest"]([])
    slot = out["encode"]([number, parent, [path, event], out["fingerprint"](new), reply])
    return out["Server"](new, p["seal"](new), parent), slot, revision


def publish(disk, path, number):
    """Yield durable states. Only a final ack delivers a reply to the caller."""
    server, slot, revision, count = disk
    if (type(count) is not int or not 1 <= number <= len(events)
            or path not in p["s"]["paths"] or count not in (number - 1, number)):
        return
    if count == number and server.cut.number == number - 1:
        repaired = out["restart"](server, revision, slot)
        if (not repaired or repaired[2] != 1
                or json.loads(slot)[0][2][0] != path):
            return
        disk = disk._replace(server=repaired[0])
        yield "repair", disk, None
        target = revision
    elif server.cut.number == number - 1 and count == number - 1:
        new, planned, target = prepare(disk, path, number)
        if slot != planned:
            if not (admit(disk) if count else disk == empty()):
                return
            disk = disk._replace(slot=planned)
            yield "slot", disk, None
        disk = disk._replace(server=new)
        yield "server", disk, None
    elif server.cut.number == number:
        target = pack(json.loads(server.cut.image)[1])
    else:
        return

    result = out["restart"](disk.server, target, disk.slot)
    if not result or result[2] or json.loads(disk.slot)[0][2][0] != path:
        return
    if revision != target:
        if count == number or int(revision) + 1 != int(target):
            return
        disk = disk._replace(revision=target)
        yield "revision", disk, None
    if count < number:
        disk = disk._replace(count=count + 1)
        yield "counter", disk, None
    if admit(disk) == result:
        yield "ack", disk, result[1]


def verify(path, cuts, expected, trace):
    n = expected.count
    names = [name for name, _, _ in trace]
    order = ["slot", "server", "revision", "counter", "ack"]
    if cuts[n - 1][1] == (cuts[n - 2][1] if n > 1 else b"0"):
        order.remove("revision")
    check(names == order, "duplicate effect or publication order")
    for name, state, reply in trace[:-1]:
        check(reply is None, "early reply")
        check(state.count == n - int(name != "counter"), "early counter")
        if name == "counter":
            check(state == expected, "incomplete counter publication")
        else:
            check(admit(state) is None, "partial publication")
    check(trace[-1] == ("ack", expected, cuts[n - 1][4]), "wrong completion")
    out["verify"](path, cuts, n - 1, expected.server, admit(trace[-1][1]), 0)
    check(list(publish(expected, path, n)) == trace[-1:], "duplicate retry")


def histories(path):
    cuts = p["journal"](path)
    disks = [Disk(server, slot, row[1], i)
             for i, ((server, slot), row) in enumerate(
                 zip(out["capture"](path, cuts), cuts, strict=True), 1)]
    return cuts, disks


def experiment():
    totals = Counter()
    histories_by_path = {path: histories(path) for path in p["s"]["paths"]}
    for path, (cuts, disks) in histories_by_path.items():
        old = empty()
        for disk in disks:
            n = disk.count
            trace = list(publish(old, path, n))
            verify(path, cuts, disk, trace)
            totals["intact"] += 1
            totals["counter_writes"] += sum(t[0] == "counter" for t in trace)
            for i in range(len(trace) - 1):
                for boundary in (i, i + 1):
                    saved = trace[boundary - 1][1] if boundary else old
                    retry = list(publish(saved, path, n))
                    verify(path, cuts, disk, trace[:boundary] + retry)
                    totals["interruptions"] += 1
                    totals["retry_counter_writes"] += sum(t[0] == "counter" for t in retry)
            if old.count:
                fault = disk._replace(server=old.server, slot=old.slot)
                control = out["restart"](old.server, disk.revision, old.slot)
                check(admit(fault) is None and not list(publish(fault, path, n)),
                      "acknowledged loss")
                if old.revision == disk.revision:
                    check(control == (old.server, cuts[n - 2][4], 0), "control")
                    check(cuts[n - 2][3] != cuts[n - 1][3], "unchanged control")
                    current = disk._replace(server=old.server)
                    repair = list(publish(current, path, n))
                    check(repair == [("repair", disk, None), trace[-1]], "server loss")
                    totals["server_repairs"] += 1
                    totals["silent_outbox"] += 1
                    totals["unresolved_shared"] += 1
                else:
                    check(control is None, "commit gate")
                    totals["commit_stops"] += 1
            for other, (_, alternatives) in histories_by_path.items():
                donor = alternatives[n - 1]
                if (other != path and donor.revision == disk.revision
                        and donor.server.cut != disk.server.cut):
                    totals["different_equal_height"] += 1
                    totals["wrong_admits"] += int(admit(disk._replace(
                        server=donor.server, slot=donor.slot)) is not None)
            old = disk
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))

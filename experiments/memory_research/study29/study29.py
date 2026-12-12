"""Atomic count and digest with a predecessor witness in the client slot."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

base = run_path(str(Path(__file__).resolve().parents[1] / "study28" / "study28.py"))
out, check = base["out"], base["check"]


class Saved(NamedTuple):
    disk: tuple
    witness: bytes
    anchor: bytes


def slot_hash(disk, witness):
    return sha256(witness + disk.slot).digest()


def bind(count, fingerprint, slot):
    return sha256(base["pack"](count) + bytes.fromhex(fingerprint) + slot).digest()


def seal(disk, witness):
    key = out["fingerprint"](disk.server.cut) if disk.count else out["digest"]([])
    return bind(disk.count, key, slot_hash(disk, witness))


def initial():
    disk = base["empty"]()
    return Saved(disk, b"", seal(disk, b""))


def admit(saved):
    disk, witness, anchor = saved
    if anchor == seal(disk, witness):
        return base["admit"](disk)
    return None


def linked(saved):
    disk, witness, anchor = saved
    return anchor == bind(disk.count, disk.server.parent, witness)


def publish(saved, path, number):
    """Filter proposed writes before persistence. Keep both extended writes atomic."""
    disk, witness, anchor = saved
    if (type(number) is not int or type(disk.count) is not int
            or not 1 <= number <= len(base["events"])
            or path not in base["p"]["s"]["paths"]):
        return
    if disk.count == number - 1:
        if disk.server.cut.number == number:
            if not linked(saved):
                return
        elif disk.server.cut.number == disk.count:
            if anchor != seal(disk, witness):
                # The new slot may already have overwritten the previous slot.
                key = out["fingerprint"](disk.server.cut) if disk.count else out["digest"]([])
                if anchor != bind(disk.count, key, witness):
                    return
                if disk.slot != base["prepare"](disk, path, number)[1]:
                    return
    for name, updated, reply in base["publish"](disk, path, number):
        if name == "slot":
            witness = slot_hash(disk, witness)
        elif name == "server":
            if not linked(Saved(updated, witness, anchor)):
                return
        elif name == "counter":
            anchor = seal(updated, witness)
        current = Saved(updated, witness, anchor)
        if name in ("repair", "ack") and admit(current) is None:
            return
        yield name, current, reply


def history(path):
    cuts, disks = base["histories"](path)
    states = [initial()]
    for disk in disks:
        old = states[-1]
        witness = slot_hash(old.disk, old.witness)
        states.append(Saved(disk, witness, seal(disk, witness)))
    return cuts, states


def verify(path, cuts, expected, trace):
    plain = [(name, state.disk, reply) for name, state, reply in trace]
    base["verify"](path, cuts, expected.disk, plain)
    for name, state, _ in trace:
        if name in ("counter", "ack"):
            check(state == expected and admit(state), "incorrect publication")
        else:
            check(admit(state) is None, "early admission")
    check(list(publish(expected, path, expected.disk.count)) == trace[-1:], "duplicate")


def swap(target, donor):
    return target._replace(witness=donor.witness, disk=target.disk._replace(
        server=donor.disk.server, slot=donor.disk.slot))


def substitutions(t, path, old, current, donor):
    n = current.disk.count
    fault = swap(current, donor)
    pending = fault._replace(anchor=old.anchor, disk=fault.disk._replace(count=n - 1))
    t["pairs"] += 1
    t["count_wrong"] += int(base["admit"](fault.disk) is not None)
    t["digest_wrong"] += int(admit(fault) is not None)
    t["count_pending"] += int(bool(list(base["publish"](pending.disk, path, n))))
    t["linked_pending"] += int(linked(pending))
    for state in (fault, pending):
        check(admit(state) is None and not list(publish(state, path, n)), "wrong state")
    # Stronger control outside the intact-record fault model. Relabel and reseal.
    fields = json.loads(donor.disk.slot)[0]
    fields[2][0] = path
    relabeled = pending._replace(disk=pending.disk._replace(slot=out["encode"](fields)))
    plain = list(base["publish"](relabeled.disk, path, n))
    guarded = list(publish(relabeled, path, n))
    t["relabeled_count"] += int(bool(plain))
    t["relabeled_digest"] += int(bool(guarded))


def experiment():
    t = Counter()
    runs = {path: history(path) for path in base["p"]["s"]["paths"]}
    for path, (cuts, states) in runs.items():
        for n, current in enumerate(states[1:], 1):
            old = states[n - 1]
            trace = list(publish(old, path, n))
            verify(path, cuts, current, trace)
            t["intact"] += 1
            for i, (name, state, _) in enumerate(trace[:-1]):
                t["writes"] += 1
                if name == "slot":
                    t["slot_bytes"] += len(state.witness)
                if name == "counter":
                    t["counter_bytes"] += len(state.anchor)
                for j in (i, i + 1):
                    saved = trace[j - 1][1] if j else old
                    retry = list(publish(saved, path, n))
                    verify(path, cuts, current, trace[:j] + retry)
                    t["interruptions"] += 1
            if n > 1:
                lost = swap(current, old)
                check(admit(lost) is None and not list(publish(lost, path, n)), "loss")
                if old.disk.revision == current.disk.revision:
                    t["shared_stops"] += 1
                    single = current._replace(disk=current.disk._replace(server=old.disk.server))
                    repair = list(publish(single, path, n))
                    check(repair == [("repair", current, None), trace[-1]], "repair")
                    out["verify"](path, cuts, n - 1, current.disk.server, admit(repair[0][1]), 0)
                    t["repairs"] += 1
                else:
                    t["revision_stops"] += 1
            for other, (_, alternatives) in runs.items():
                donor = alternatives[n]
                if (other != path and donor.disk.revision == current.disk.revision
                        and donor.disk.server.cut != current.disk.server.cut):
                    substitutions(t, path, old, current, donor)
    return dict(t)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))

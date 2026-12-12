"""Serial synthetic edit recovery with an independent atomic prepare record."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

prior = run_path(str(Path(__file__).resolve().parents[1] / "study29" / "study29.py"))
base, check = prior["base"], prior["check"]
pack, encode = base["pack"], prior["out"]["encode"]
paths = base["p"]["s"]["paths"]


class State(NamedTuple):
    saved: tuple
    intent: bytes = b""


def commitment(source, slot):
    # The canonical slot covers event, parent, resulting image and log hash, reply.
    return source + sha256(pack([source.decode(), slot.decode()])).digest()


def read(state):
    return None if state.intent else prior["admit"](state.saved)


def publish(state, path, n):
    saved, intent = state
    disk = saved.disk
    if (type(n) is not int or not 1 <= n <= len(base["events"])
            or path not in paths or type(disk.count) is not int):
        return
    if disk.count == n - 1:
        if (disk.server.cut.number == disk.count
                and (prior["admit"](saved) if disk.count else saved == prior["initial"]())):
            slot = base["prepare"](disk, path, n)[1]
            planned = commitment(disk.revision, slot)
            if not intent:
                intent = planned
                yield "prepare", State(saved, intent), None
            elif intent != planned:
                return
        else:
            if not intent:
                return
            source = intent[:-32]
            if intent != commitment(source, disk.slot):
                return
            if disk.revision != source:
                if (disk.server.cut.number != n
                        or disk.revision != pack(json.loads(disk.server.cut.image)[1])
                        or int(disk.revision) != int(source) + 1):
                    return
    elif intent or disk.count != n:
        return
    for name, new, reply in prior["publish"](saved, path, n):
        if name == "slot" and commitment(disk.revision, new.disk.slot) != intent:
            return
        if name == "counter":
            intent = b""
        yield name, State(new, intent), reply


def alter(saved):
    fields = json.loads(saved.disk.slot)[0]
    fields[-1] = ["wrong"]
    return saved._replace(disk=saved.disk._replace(slot=encode(fields)))


def verify(path, cuts, expected, trace):
    check(trace[0][0] == "prepare" and trace[0][2] is None, "prepare order")
    for name, state, _ in trace:
        pending = name not in ("counter", "ack")
        check(bool(state.intent) == pending, "prepare lifetime")
        if pending:
            check(read(state) is None, "early read")
    prior["verify"](path, cuts, expected, [
        (name, state.saved, reply) for name, state, reply in trace[1:]
    ])
    check(list(publish(State(expected), path, expected.disk.count)) == trace[-1:],
          "duplicate effect")


def attacks(t, path, n, trace, expected):
    for name, state, _ in trace:
        if name not in ("slot", "server", "revision"):
            continue
        changed = alter(state.saved)
        check(changed != state.saved, "unchanged control")
        fault = State(changed, state.intent)
        check(read(fault) is None and not list(publish(fault, path, n)), "altered")
        t["refused_" + name] += 1
        plain = list(prior["publish"](changed, path, n))
        if plain:
            check(plain[-1][0] == "ack" and plain[-1][2] == ("wrong",)
                  and plain[-1][2] != expected, "control outcome")
            t["wrong_" + name] += 1
            t["wrong_null"] += int(expected is None)
        else:
            t["prior_stops"] += 1


def regressions(t, path, cuts, n, old, current, trace, runs):
    swap = prior["swap"]
    if n > 1:
        lost = State(swap(current, old))
        check(read(lost) is None and not list(publish(lost, path, n)), "rollback")
        if current.disk.revision == old.disk.revision:
            t["shared_stops"] += 1
            single = State(current._replace(disk=current.disk._replace(server=old.disk.server)))
            repair = list(publish(single, path, n))
            check(repair == [("repair", State(current), None), trace[-1]], "repair")
            prior["out"]["verify"](path, cuts, n - 1, current.disk.server,
                                   read(repair[0][1]), 0)
            t["repairs"] += 1
        else:
            t["revision_stops"] += 1
    pending = trace[-3][1]
    for other, (_, states) in runs.items():
        donor = states[n]
        if (other == path or donor.disk.revision != current.disk.revision
                or donor.disk.server.cut == current.disk.server.cut):
            continue
        committed = State(swap(current, donor))
        mixed = State(swap(pending.saved, donor), pending.intent)
        fields = json.loads(donor.disk.slot)[0]
        fields[2][0] = path
        relabeled = mixed.saved._replace(disk=mixed.saved.disk._replace(slot=encode(fields)))
        for fault in (committed, mixed, State(relabeled, pending.intent)):
            check(read(fault) is None and not list(publish(fault, path, n)), "swap")
        t["pairs"] += 1


def experiment():
    runs = {path: prior["history"](path) for path in paths}
    t = Counter()
    for path, (cuts, states) in runs.items():
        for n, current in enumerate(states[1:], 1):
            old = states[n - 1]
            trace = list(publish(State(old), path, n))
            verify(path, cuts, current, trace)
            t["intact"] += 1
            # Atomic replacement of count, anchor and optional trailing intent.
            record = bytes([old.disk.count]) + old.anchor + trace[0][1].intent
            t["extra_bytes"] += len(record)
            t["peak_extra"] = max(t["peak_extra"], len(trace[0][1].intent))
            for i, (name, _, _) in enumerate(trace[:-1]):
                t["writes"] += 1
                for j in (i, i + 1):
                    start = trace[j - 1][1] if j else State(old)
                    verify(path, cuts, current, trace[:j] + list(publish(start, path, n)))
                    t["interruptions"] += 1
                    if name != "prepare":
                        plain = [(k, s.saved, r) for k, s, r in trace[1:j]]
                        plain.extend(prior["publish"](start.saved, path, n))
                        prior["verify"](path, cuts, current, plain)
                        t["prior_interruptions"] += 1
            attacks(t, path, n, trace, cuts[n - 1][4])
            regressions(t, path, cuts, n, old, current, trace, runs)
    return dict(t)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))

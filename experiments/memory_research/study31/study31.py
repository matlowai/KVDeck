"""Serial synthetic reply recovery. Each yielded write is atomic."""
from collections import Counter
import json
from pathlib import Path
from runpy import run_path

lab = Path(__file__).resolve().parents[1]
old = run_path(str(lab / "study30" / "study30.py"))
State, read, check = old["State"], old["read"], old["check"]
pack, encode, prior = old["pack"], old["encode"], old["prior"]


def frame(slot):
    reply = pack(json.loads(slot)[0][-1])
    return len(reply).to_bytes(2, "big") + reply


def replace(saved, fields):
    return saved._replace(disk=saved.disk._replace(slot=encode(fields)))


def publish(state, path, n):
    """Store frame and original intent together. Validate before any repair."""
    saved, record = state
    disk = saved.disk
    if not record:
        for name, step, reply in old["publish"](state, path, n):
            if name == "prepare":
                slot = old["base"]["prepare"](disk, path, n)[1]
                record = frame(slot) + step.intent
            yield name, State(step.saved, record if step.intent else b""), reply
        return

    end = 2 + int.from_bytes(record[:2], "big")
    intent = record[end:]
    if len(intent) <= 32 or type(n) is not int or disk.count != n - 1:
        return
    source = intent[:-32]
    prepared = prior["admit"](saved) if disk.count else saved == prior["initial"]()
    repair = False
    if prepared:
        if path not in old["paths"] or not 1 <= n <= len(old["base"]["events"]):
            return
        slot = old["base"]["prepare"](disk, path, n)[1]
    else:
        try:
            fields, checksum = json.loads(disk.slot)
            if (not isinstance(fields, list) or len(fields) != 5
                    or pack([fields, checksum]) != disk.slot):
                return
            resealed = encode(fields) == disk.slot
            fields[-1] = json.loads(record[2:end])
            slot = encode(fields)
            if not resealed and checksum != json.loads(slot)[1]:
                return
        except (ValueError, TypeError):
            return
        repair = slot != disk.slot
    if frame(slot) != record[:end] or old["commitment"](source, slot) != intent:
        return
    if repair:
        saved = replace(saved, fields)
    # Dry-run the inherited guards, including path, witness and revision.
    tail = list(old["publish"](State(saved, intent), path, n))
    if not tail or tail[-1][0] != "ack":
        return
    if repair:
        yield "restore", State(saved, record), None
    for name, step, reply in tail:
        yield name, State(step.saved, record if step.intent else b""), reply


def refuse(state, path, n):
    check(read(state) is None and not list(publish(state, path, n)), "unsafe retry")


def faults(t, path, cuts, current, trace, i):
    n = current.disk.count
    name, pending, _ = trace[i]
    changed = old["alter"](pending.saved)
    fault = State(changed, pending.intent)
    original = State(changed, pending.intent[len(frame(pending.saved.disk.slot)):])
    check(not list(old["publish"](original, path, n)), "digest control")
    check(read(fault) is None and read(pending) is None, "early reader")
    t["stops"] += 1
    for field, key in ((2, "request"), (3, "result")):
        fields = json.loads(changed.disk.slot)[0]
        if field == 2:
            fields[2][1] = ["other"]
        else:
            fields[3] = ("1" if fields[3][0] == "0" else "0") + fields[3][1:]
        refuse(State(replace(changed, fields), pending.intent), path, n)
        t[key] += 1

    expected = [("restore", pending, None)] + trace[i + 1:]
    fields = json.loads(changed.disk.slot)[0]
    disk = pending.saved.disk
    stale = disk._replace(slot=pack([fields, json.loads(disk.slot)[1]]))
    unsealed = State(pending.saved._replace(disk=stale), pending.intent)
    check(read(unsealed) is None, "unsealed reader")
    check(list(publish(unsealed, path, n)) == expected, "stale checksum")
    t["stale_checksum"] += 1
    retry = list(publish(fault, path, n))
    check(retry == expected, "incorrect repair")
    for j, start in enumerate((fault, retry[0][1])):
        resumed = retry[:j] + list(publish(start, path, n))
        check(resumed == expected, "interrupted repair")
        old["verify"](path, cuts, current, trace[:i + 1] + resumed[1:])
        t["repair_interruptions"] += 1
    t["restored_" + name] += 1
    t["nulls"] += int(trace[-1][2] is None)
    t["repair_bytes"] += len(pending.saved.disk.slot)


def regressions(t, runs, path, n, trace):
    cuts, states = runs[path]
    current, previous = states[n], states[n - 1]
    swap = prior["swap"]
    refuse(State(old["alter"](current)), path, n)
    if n > 1:
        refuse(State(swap(current, previous)), path, n)
        if current.disk.revision == previous.disk.revision:
            t["shared"] += 1
            single = current._replace(disk=current.disk._replace(server=previous.disk.server))
            repair = list(publish(State(single), path, n))
            check(repair == [("repair", State(current), None), trace[-1]], "server loss")
            prior["out"]["verify"](path, cuts, n - 1, current.disk.server,
                                   read(repair[0][1]), 0)
            t["single"] += 1
        else:
            t["revision"] += 1
    pending = trace[-3][1]
    for other, (_, alternatives) in runs.items():
        donor = alternatives[n]
        if (other == path or donor.disk.revision != current.disk.revision
                or donor.disk.server.cut == current.disk.server.cut):
            continue
        refuse(State(swap(current, donor)), path, n)
        mixed = swap(pending.saved, donor)
        refuse(State(mixed, pending.intent), path, n)
        fields = json.loads(mixed.disk.slot)[0]
        fields[2][0] = path
        refuse(State(replace(mixed, fields), pending.intent), path, n)
        t["pairs"] += 1


def experiment():
    runs = {path: prior["history"](path) for path in old["paths"]}
    t = Counter()
    for path, (cuts, states) in runs.items():
        for n, current in enumerate(states[1:], 1):
            start = State(states[n - 1])
            trace = list(publish(start, path, n))
            old["verify"](path, cuts, current, trace)
            check(list(publish(State(current), path, n)) == trace[-1:], "duplicate")
            extra = len(frame(current.disk.slot))
            t["frame_bytes"] += extra
            t["peak"] = max(extra, t["peak"])
            t["intact"] += 1
            for i, (name, _, _) in enumerate(trace[:-1]):
                t["writes"] += 1
                for j in (i, i + 1):
                    saved = trace[j - 1][1] if j else start
                    check(list(publish(saved, path, n)) == trace[j:], "intact retry")
                    t["interruptions"] += 1
                if name in ("slot", "server", "revision"):
                    faults(t, path, cuts, current, trace, i)
            regressions(t, runs, path, n, trace)
    return dict(t)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))

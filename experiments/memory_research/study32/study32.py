"""Serial synthetic edits with a reply frame in the atomic counter record."""
from collections import Counter
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

lab = Path(__file__).resolve().parents[1]
pending = run_path(str(lab / "study31" / "study31.py"))
old, prior = pending["old"], pending["prior"]
check, frame, pack = pending["check"], pending["frame"], pending["pack"]
Base = pending["State"]


class State(NamedTuple):
    base: Base
    last: bytes = b""


def committed(saved):
    return State(Base(saved), frame(saved.disk.slot) if saved.disk.count else b"")


def read(state):
    return pending["read"](state.base)


def rebuild(saved, last):
    """Change only the answer and its checksum. Never update the anchor."""
    slot = saved.disk.slot
    try:
        fields, checksum = json.loads(slot)
        if (not isinstance(fields, list) or len(fields) != 5
                or slot != pack([fields, checksum])):
            return None
        sealed = slot == pending["encode"](fields)
        fields[-1] = json.loads(last[2:])
        fixed = pending["replace"](saved, fields)
        if frame(fixed.disk.slot) != last:
            return None
        if not sealed and checksum != json.loads(fixed.disk.slot)[1]:
            return None
        if prior["admit"](fixed) is not None:
            return fixed
    except (TypeError, ValueError):
        return None


def publish(state, path, n):
    base, last = state
    saved, intent = base
    disk = saved.disk
    if type(n) is not int or type(disk.count) is not int:
        return
    if intent and last:
        return
    if not intent and disk.count and n == disk.count:
        fixed = rebuild(saved, last)
        if fixed is not None and fixed != saved:
            restored = State(Base(fixed), last)
            ack = list(pending["publish"](restored.base, path, n))
            if len(ack) == 1 and ack[0][:2] == ("ack", restored.base):
                yield "restore", restored, None
                yield "ack", restored, ack[0][2]
            return
        if fixed is None:
            # Preserve the independent server recovery path only.
            if disk.server.cut.number != n - 1 or frame(disk.slot) != last:
                return
    for name, step, reply in pending["publish"](base, path, n):
        if name == "prepare":
            last = b""
        elif name == "counter":
            last = frame(step.saved.disk.slot)
        yield name, State(step, last), reply


def refuse(state, path, n):
    check(read(state) is None and not list(publish(state, path, n)), "unsafe fault")


def substitutions(t, path, cuts, n, current, ack):
    changed = old["alter"](current)
    fault = State(Base(changed), ack[1].last)
    pending["refuse"](fault.base, path, n)
    check(read(fault) is None, "early admission")
    t["cleared_stops"] += 1
    expected = [("restore", ack[1], None), ack]
    for j, start in enumerate((fault, ack[1])):
        retry = expected[:j] + list(publish(start, path, n))
        check(retry == expected, "interrupted replacement")
        prior["out"]["verify"](path, cuts, n - 1, current.disk.server,
                               read(retry[-1][1]), 0)
        t["cuts"] += 1
    t["exact"] += 1
    t["nulls"] += int(ack[2] is None)
    t["restore_bytes"] += len(current.disk.slot)
    fields = json.loads(changed.disk.slot)[0]
    stale = pack([fields, json.loads(current.disk.slot)[1]])
    raw = changed._replace(disk=changed.disk._replace(slot=stale))
    check(list(publish(State(Base(raw), fault.last), path, n)) == expected,
          "original checksum")
    for index in (2, 3):
        fields = json.loads(changed.disk.slot)[0]
        if index == 2:
            fields[2][1] = ["other"]
        else:
            fields[3] = ("0" if fields[3][0] != "0" else "1") + fields[3][1:]
        refuse(State(Base(pending["replace"](changed, fields)), fault.last), path, n)
        t["mixed"] += 1


def boundaries(t, runs, path, n, trace):
    _, states = runs[path]
    current, previous = states[n], states[n - 1]
    last = trace[-1][1].last
    if n > 1:
        for name, step, _ in trace[:-1]:
            check(not list(publish(step, path, n - 1)), "stale acknowledgement")
            if name != "counter":
                check(not step.last and read(step) is None, "retained old reply")
            t["expired"] += 1
        refuse(State(Base(prior["swap"](current, previous)), last), path, n)
        if current.disk.revision == previous.disk.revision:
            disk = current.disk._replace(server=previous.disk.server)
            lost = State(Base(current._replace(disk=disk)), last)
            check(list(publish(lost, path, n)) ==
                  [("repair", committed(current), None), trace[-1]], "server loss")
            t["single"] += 1
        else:
            t["revision"] += 1
    for other, (_, alternatives) in runs.items():
        donor = alternatives[n]
        if (other != path and current.disk.revision == donor.disk.revision
                and current.disk.server.cut != donor.disk.server.cut):
            refuse(State(Base(prior["swap"](current, donor)), last), path, n)
            t["pairs"] += 1


def experiment():
    t = Counter()
    runs = {path: prior["history"](path) for path in old["paths"]}
    for path, (cuts, states) in runs.items():
        for n, current in enumerate(states[1:], 1):
            start = committed(states[n - 1])
            trace = list(publish(start, path, n))
            plain = [(k, s.base, r) for k, s, r in trace]
            check(plain == list(pending["publish"](start.base, path, n)), "write drift")
            old["verify"](path, cuts, current, plain)
            check(trace[-2][1] == trace[-1][1] == committed(current), "counter")
            for i, (name, step, _) in enumerate(trace[:-1]):
                t["writes"] += 1
                for j in (i, i + 1):
                    cut = trace[j - 1][1] if j else start
                    check(list(publish(cut, path, n)) == trace[j:], "retry drift")
                    t["intact_cuts"] += 1
                if name in ("slot", "server", "revision"):
                    fault = State(Base(old["alter"](step.base.saved), step.base.intent))
                    check(list(publish(fault, path, n)) ==
                          [("restore", step, None)] + trace[i + 1:], "pending drift")
                    t["pending"] += 1
            size = len(trace[-2][1].last)
            t["counter_bytes"] += size
            t["peak"] = max(t["peak"], size)
            substitutions(t, path, cuts, n, current, trace[-1])
            boundaries(t, runs, path, n, trace)
    return dict(t)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))

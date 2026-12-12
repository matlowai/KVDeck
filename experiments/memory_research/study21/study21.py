"""Six-round conditional drain with a serialized writer and prefix retirement."""
from collections import Counter
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

prior = run_path(str(Path(__file__).resolve().parents[1] / "study20" / "study20.py"))
base, writer = prior["base"], prior["writer"]
edit = writer["previous"]["edit"]
arms = ("refresh", "fixed", "recheck")
paths = ("NN", "NT", "TN", "TT")


class Intent(NamedTuple):
    client: int
    seq: int
    action: str
    parent: int
    observed: int


def require(ok):
    if not ok:
        raise AssertionError("conditional replay diverged")


def value(root):
    return int(root.source[5:-4])


def issue(state, request, arm):
    """One atomic transition. Conflicts consume a sequence but no data revision."""
    root, blob = state
    marks, pending, rows = json.loads(blob)
    client, seq, action, parent, observed = request
    if seq <= marks[client]:
        return state, "retired"
    key = f"{client}.{seq}"
    for saved, payload, answer in rows:
        if saved == key:
            if payload != list(request):
                raise ValueError("changed intent")
            return state, tuple(answer)
    if arm not in arms or action not in ("T", "N", "restore", "conditional"):
        raise ValueError("unknown policy or action")
    refuse = action == "conditional" and (
        (arm == "fixed" and parent != root.revision)
        or (arm == "recheck" and observed != value(root)))
    if refuse:
        status = "conflict"
    else:
        status = "applied"
        if action == "N":
            root = root._replace(neighbor=root.neighbor + 1, revision=root.revision + 1)
        else:
            new = observed if action == "restore" else root.caller[1]
            root, work = edit(root, root.revision, 5, root.source[5:-4],
                              str(new).encode())
            require(work > 0)
    reply = (status, root.revision, value(root))
    rows.append([key, request, reply])
    return (root, base["encode"]([marks, pending, rows])), reply


def canonical(target, revision, neighbor):
    return writer["expected"](target, revision)._replace(neighbor=neighbor)


def run(path, arm):
    if path not in paths + ("TR",):
        raise ValueError("unknown schedule")
    state = canonical(1, 0, 0), base["initial"]()[1]
    queue = []
    target, rev, neighbor = 1, 0, 0

    def ack(c, i):
        return base["acknowledge"](state, c, i, "prefix", Counter())

    for event, c, i in base["schedule"](6):
        if event == "ack":
            if c or i <= 4:
                state = ack(c, i)
            continue
        root, blob = state
        marks = json.loads(blob)[0]
        if i - marks[c] > 4:
            require(c == 0 and i in (5, 6))
            action = "conditional" if i == 5 else "T"
            queue.append(Intent(c, i, action, root.revision, value(root)))
            continue
        action = "T" if i <= 4 else path[i - 5]
        if action == "N":
            neighbor += 1
        elif action == "R":
            action = "restore"
            target = 256
        else:
            target *= 2
        state, reply = issue(state, Intent(c, i, action, rev, 256), arm)
        rev += 1
        require(state[0] == canonical(target, rev, neighbor))
        require(reply == ("applied", rev, target))

    fifth, sixth = queue
    require(fifth == Intent(0, 5, "conditional", 8, 256))
    require(json.loads(state[1]) == [[4, 6], [[], []], []])
    require(rev == 10)
    state, reply = issue(state, fifth, arm)
    status = reply[0]
    require(status in ("applied", "conflict"))
    applied = status == "applied"
    if applied:
        target *= 2
        rev += 1
    require(reply == (status, rev, target))
    require(state[0] == canonical(target, rev, neighbor))
    require(issue(state, fifth, arm) == (state, reply))
    state = ack(0, 5)
    require(issue(state, fifth, arm) == (state, "retired"))
    state, last = issue(state, sixth, arm)
    require(last == ("applied", rev + 1, target * 2))
    state = ack(0, 6)
    require(state[0] == canonical(target * 2, rev + 1, neighbor))
    require(json.loads(state[1]) == [[6, 6], [[], []], []])
    require(issue(state, fifth, arm) == (state, "retired"))
    return reply


def experiment():
    results = {arm: {path: run(path, arm) for path in paths} for arm in arms}
    for path in paths:
        expected = "applied" if path == "NN" else "conflict"
        require(results["recheck"][path][0] == expected)
        require(results["fixed"][path][0] == "conflict")
        require(results["refresh"][path][0] == "applied")
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

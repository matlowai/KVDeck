"""Atomic receipt retirement on the synthetic study 18 writer."""
from collections import Counter
import json
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study18" / "study18.py"))
check = prior["check"]


def encode(value):
    return json.dumps(value, separators=(",", ":")).encode()


def initial():
    image = prior["previous"]["Image"](0, (prior["expected"](1, 0),))
    return image, encode([[0, 0], [[], []], []])


def submit(state, client, seq, parent, policy, cost):
    image, blob = state
    marks, pending, rows = json.loads(blob)
    cost["mark_checks"] += 1
    if seq <= marks[client]:
        return state, "retired"
    root = prior["Root"](image, tuple(map(encode, rows)))
    try:
        result, reply = prior["finish"](root, (f"{client}.{seq}", parent, "double"), cost)
    except ValueError as error:
        if str(error) != "stale parent":
            raise
        return state, "missing"
    records = result.records[-1:] if policy == "newest" else result.records
    return (result.image, encode([marks, pending, list(map(json.loads, records))])), reply


def acknowledge(state, client, seq, policy, cost):
    """Trusted individual acknowledgements for committed requests only."""
    image, blob = state
    marks, pending, rows = json.loads(blob)
    waiting = set(pending[client])
    if seq > marks[client]:
        waiting.add(seq)
    if policy == "maximum" and waiting:
        marks[client] = max(waiting)
        waiting.clear()
    while marks[client] + 1 in waiting:
        marks[client] += 1
        waiting.remove(marks[client])
    pending[client] = sorted(waiting)
    if policy in ("prefix", "maximum"):
        kept = []
        for row in rows:
            cost["retirement_scans"] += 1
            owner, number = map(int, row[0].split("."))
            if number > marks[owner]:
                kept.append(row)
        rows = kept
    return image, encode([marks, pending, rows])


def schedule(n):
    for seq in range(1, n + 1):
        yield "write", 0, seq
        yield "write", 1, seq
        yield "ack", 1, seq
        if seq % 2 == 0:
            yield "ack", 0, seq
    for seq in reversed(range(1, n + 1, 2)):
        yield "ack", 0, seq


def run(policy, n):
    state = initial()
    cost = Counter(peak=len(state[1]), probes=0, retirement_scans=0, lost=0)
    requests = {}
    delivered = set()
    for event, client, seq in schedule(n):
        if event == "write":
            parent = len(requests)
            state, reply = submit(state, client, seq, parent, policy, cost)
            requests[client, seq] = parent
            check(reply == (parent + 1, 2 ** (parent + 1)))
        else:
            delivered.add((client, seq))
            state = acknowledge(state, client, seq, policy, cost)
        image, blob = state
        revision = len(requests)
        check(prior["read"](image) == prior["expected"](2 ** revision, revision))
        cost["peak"] = max(cost["peak"], len(blob))
        if (0, 1) not in delivered:
            cost["delay_end"] = len(blob)
        if event != "ack":
            continue
        # Independent oracle from the first hole in each client's delivery log.
        limits = [next((i for i in range(1, n + 1) if (c, i) not in delivered),
                       n + 1) - 1 for c in range(2)]
        if policy != "maximum":
            check(json.loads(blob)[0] == limits)
        for (c, i), parent in requests.items():
            retired = i <= limits[c]
            for version in (parent, revision) if retired else (parent,):
                after, answer = submit(state, c, i, version, policy, cost)
                check(after == state)
                if retired:
                    check(answer == "retired")
                    cost["rejected"] += 1
                elif (c, i) not in delivered:
                    cost["outstanding"] += 1
                    cost["lost"] += answer != (parent + 1, 2 ** (parent + 1))
                elif policy in ("prefix", "full"):
                    check(answer == (parent + 1, 2 ** (parent + 1)))
    cost["final"] = len(state[1])
    cost["record_bytes"] = sum(len(encode(row)) for row in json.loads(state[1])[2])
    return dict(cost)


def experiment():
    results = {}
    for n in (2, 8, 32):
        arms = {p: run(p, n) for p in ("full", "newest", "prefix", "maximum")}
        check(arms["full"]["lost"] == arms["prefix"]["lost"] == 0)
        check(arms["newest"]["lost"] > 0 and arms["maximum"]["lost"] > 0)
        check(arms["prefix"]["final"] < arms["full"]["record_bytes"])
        results[n] = arms
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

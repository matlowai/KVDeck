"""Synthetic admission and drain over study 19 prefix retirement."""
from collections import Counter, deque
import json
from pathlib import Path
from runpy import run_path

base = run_path(str(Path(__file__).resolve().parents[1] / "study19" / "study19.py"))
writer = base["prior"]
submit = base["submit"]
check = base["check"]


def run(window=None, rounds=32):
    if rounds < 1 or (window is not None and window < 1):
        raise ValueError("positive rounds and capacity required")
    state = base["initial"]()
    queue = deque()
    issued = [0, 0]
    marks = [0, 0]
    delivered = set()
    parents = {}
    peaks = [0, 0]
    work = Counter()
    stats = Counter(server=0, combined=0, queue=0, stalled=0,
                    retired=0, recovered=0, outstanding=0)

    def sample():
        image, blob = state
        rev = len(parents)
        check(writer["read"](image) == writer["expected"](2 ** rev, rev))
        saved, waiting, rows = json.loads(blob)
        check(marks == saved)
        for c in range(2):
            pending = sorted(i for owner, i in delivered if owner == c and i > marks[c])
            check(waiting[c] == pending)
            count = sum(row[0].startswith(f"{c}.") for row in rows)
            check(count == issued[c] - marks[c])
            check(window is None or count <= window)
            peaks[c] = max(peaks[c], count)
        size = len(base["encode"](list(queue))) if queue else 0
        stats["server"] = max(stats["server"], len(blob))
        stats["queue"] = max(stats["queue"], size)
        stats["combined"] = max(stats["combined"], size + len(blob))

    def issue(c, i, action):
        nonlocal state
        check(i == issued[c] + 1 and action == "double")
        parent = writer["read"](state[0]).revision
        check(parent == len(parents))
        state, reply = submit(state, c, i, parent, "prefix", work)
        check(reply == (parent + 1, 2 ** (parent + 1)))
        parents[c, i] = parent
        issued[c] += 1
        sample()

    def ack(c, i):
        nonlocal state
        check((c, i) in parents and (c, i) not in delivered)
        delivered.add((c, i))
        while (c, marks[c] + 1) in delivered:
            marks[c] += 1
        state = base["acknowledge"](state, c, i, "prefix", work)
        sample()
        for (owner, seq), parent in parents.items():
            retired = seq <= marks[owner]
            versions = (parent, len(parents)) if retired else (parent,)
            for version in versions:
                after, reply = submit(state, owner, seq, version, "prefix", work)
                check(after == state)
                if retired:
                    check(reply == "retired")
                    stats["retired"] += 1
                else:
                    check(reply == (parent + 1, 2 ** (parent + 1)))
                    stats["recovered"] += 1
                    stats["outstanding"] += (owner, seq) not in delivered

    sample()
    for event, client, seq in base["schedule"](rounds):
        if event == "write":
            intent = (client, seq, "double")
            if window is not None and issued[client] - marks[client] >= window:
                check(client == 0)
                queue.append(intent)
                stats["stalled"] += 1
                sample()
            else:
                issue(*intent)
        elif (client, seq) in parents:
            if (client, seq) == (0, 1):
                before = issued.copy()
                check(before == [min(window or rounds, rounds), rounds])
            ack(client, seq)
        # Unissued intents have no reply to acknowledge during the delay.

    check(marks == issued)
    while queue:
        intent = queue.popleft()
        issue(*intent)
        ack(*intent[:2])
    check(marks == issued == [rounds, rounds])
    return dict(stats, records=peaks, before=before, completed=issued), parents


def experiment():
    full, original = run()
    limited, reordered = run(4)
    check(limited["server"] < full["server"])
    changed = [sum(original[c, i] != reordered[c, i] for i in range(1, 33))
               for c in range(2)]
    return dict(unlimited=full, window=limited, changed_replies=changed)


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

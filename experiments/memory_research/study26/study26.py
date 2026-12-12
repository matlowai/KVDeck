"""Synthetic recovery at each ordered event, including reply retirement."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

prior = run_path(str(Path(__file__).resolve().parents[1] / "study25" / "study25.py"))
s, codec, full = prior["s"], prior["codec"], prior["full"]
check = s["check"]


class Cut(NamedTuple):
    number: int
    image: bytes
    log: bytes


def pack(value):
    return json.dumps(value, separators=(",", ":")).encode()


def seal(cut):
    _, revision, _, _, replies, queue = json.loads(cut.image)
    digest = sha256(pack([cut.number, revision, queue, replies])).hexdigest()
    return pack([cut.number, digest])


def recover(cut, revision, receipt):
    state = prior["guarded"](cut.image, cut.log, revision)
    if state is None or seal(cut) != receipt:
        return None
    return state


def schedule():
    for kind, client, seq in s["base"]["schedule"](6):
        if client == 0 and seq > 4:
            if kind == "ack":
                continue
            kind = "enqueue"
        yield kind, client, seq
    for seq in (5, 6):
        yield "drain", 0, seq
        yield "ack", 0, seq


def step(path, state, event):
    root, queue = state
    kind, client, seq = event
    if kind == "ack":
        return (s["ack"](root, client, seq), queue), None
    if kind == "drain":
        request, *queue = queue
        check((request.client, request.seq) == (client, seq), "order")
    elif kind == "enqueue":
        action = "conditional" if seq == 5 else "T"
        request = s["Intent"](client, seq, action, root.data.revision,
                              s["value"](root.data), root.generation)
        return (root, queue + [request]), None
    else:
        action = "T" if seq <= 4 else path[seq - 5]
        request = s["Intent"](client, seq, action, root.data.revision,
                              256, root.generation)
    after, reply = s["issue"](root, request, "generation")
    check(s["issue"](after, request, "generation") == (after, reply), "retry")
    return (after, queue), reply


def journal(path):
    images, _, baseline, _ = prior["capture"](path)
    reference = prior["guarded"](*images[10], b"10")
    full["score"](path, reference, baseline)
    expected, first, following, final = full["drain"](*reference)
    state = s["initial"](), []
    rows, cuts = [], []
    revision = b"0"
    for number, event in enumerate(schedule(), 1):
        before = state[0].data
        state, reply = step(path, state, event)
        root, queue = state
        data = root.data
        if data.revision != before.revision:
            revision = prior["advance"](revision, data.revision)
            rows.append([data.revision, full["point"](before), full["point"](data)])
        if event == ("ack", 0, 1):
            check(state == reference, "gap closure")
        if event[0] == "drain":
            if event[2] == 5:
                check((reply, root) == (expected, first), "conditional")
            else:
                check(reply == following, "following")
        cut = Cut(number, codec["snapshot"](root, queue), pack(rows))
        cuts.append((cut, revision, seal(cut), state, reply))
    check(state == (final, []), "final reader")
    return cuts


def replay(path, cuts, index, state):
    check(state == cuts[index][3], "restart")
    root = state[0]
    for _, payload, answer in json.loads(root.receipts)[2]:
        request = s["Intent"](*payload)
        check(s["issue"](root, request, "generation") == (root, tuple(answer)),
              "saved retry")
    for event, row in zip(list(schedule())[index + 1:], cuts[index + 1:], strict=True):
        state, reply = step(path, state, event)
        check(reply == row[4] and state == row[3], "suffix reader")
    root, queue = state
    check(not queue and root == cuts[-1][3][0], "following write")
    for request in cuts[-5][3][1]:
        check(s["issue"](root, request, "generation") == (root, "retired"), "late")


def substitute(cut, donor, field):
    fields = json.loads(cut.image)
    fields[field] = json.loads(donor.image)[field]
    return cut._replace(image=pack(fields))


def experiment():
    counts = Counter()
    for path in s["paths"]:
        cuts = journal(path)
        counts["commits"] += int(cuts[-1][1])
        counts["updates"] += len(cuts)
        for i, (cut, revision, receipt, _, _) in enumerate(cuts):
            old = prior["guarded"](cut.image, cut.log, revision)
            current = recover(cut, revision, receipt)
            for state in (old, current):
                replay(path, cuts, i, state)
            counts["intact"] += 1
            if i and cuts[i - 1][1] == revision:
                earlier, _, previous, *_ = cuts[i - 1]
                check(recover(earlier, revision, receipt) is None, "old image")
                check(recover(earlier, revision, previous) is not None, "joint control")
                counts["joint_admits"] += 1
                check(recover(cut, revision, previous) is None, "lag")
                counts["lag_stops"] += 1
            for field, name in ((4, "replies"), (5, "queue")):
                seen = {pack(json.loads(cut.image)[field])}
                for donor, rev, *_ in cuts[:i]:
                    if rev != revision:
                        continue
                    fault = substitute(cut, donor, field)
                    key = pack(json.loads(fault.image)[field])
                    if key in seen:
                        continue
                    seen.add(key)
                    admitted = prior["guarded"](fault.image, fault.log, revision)
                    check(admitted is not None, "control stopped")
                    check(recover(fault, revision, receipt) is None, "substitution")
                    counts[name + "_old_admits"] += 1
        if path == "NN":
            cut, rev, receipt, *_ = cuts[-5]
            donor = Cut(0, prior["capture"](path)[0][8][0], b"")
            fault = substitute(cut, donor, 5)
            _, queue = prior["guarded"](fault.image, fault.log, rev)
            check([q.seq for q in queue] == [5], "lost following write")
            check(recover(fault, rev, receipt) is None, "NN loss")
            counts["prior_loss_stopped"] += 1
    counts["extra"] = counts["updates"] - counts["commits"]
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))

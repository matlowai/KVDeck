"""Synthetic restart with a separately serialized target change journal."""
import json
from pathlib import Path
from runpy import run_path

s = run_path(str(Path(__file__).resolve().parents[1] / "study22" / "study22.py"))
check, canonical, value = s["check"], s["canonical"], s["value"]
Intent, issue, ack = s["Intent"], s["issue"], s["ack"]


def snapshot(root, queue):
    data = root.data
    check(data == canonical(value(data), data.revision, data.neighbor), "reader")
    return json.dumps([data.source.decode(), data.revision, data.neighbor,
                       root.generation, root.receipts.decode(), queue]).encode()


def reopen(image, journal, policy):
    source, revision, neighbor, generation, receipts, queue = json.loads(image)
    data = canonical(int(source[5:-4]), revision, neighbor)
    check(data.source == source.encode(), "source")
    if policy == "rebuild":
        previous, last = 1, 0
        changes = json.loads(journal)
        for index, before, after in changes:
            check(last < index <= revision and before == previous and before != after,
                  "broken journal")
            previous, last = after, index
        check(previous == value(data), "journal endpoint")
        generation = len(changes)
    elif policy != "trust":
        raise ValueError("unknown policy")
    return s["Root"](data, generation, receipts.encode()), [Intent(*q) for q in queue]


def prepare(path, policy, rollback):
    check(path in s["paths"], "history")
    root, queue, journal = s["initial"](), [], b"[]"
    for event, client, seq in s["base"]["schedule"](6):
        if event == "ack":
            if client or seq <= 4:
                root = ack(root, client, seq)
            continue
        if seq - json.loads(root.receipts)[0][client] > 4:
            action = "conditional" if seq == 5 else "T"
            queue.append(Intent(client, seq, action, root.data.revision,
                                value(root.data), root.generation))
            continue
        action = "T" if seq <= 4 else path[seq - 5]
        request = Intent(client, seq, action, root.data.revision, 256, root.generation)
        before = root.data
        root, reply = issue(root, request, "generation")
        data = root.data
        check(reply == ("applied", before.revision + 1, value(data)), "write")
        if before.source != data.source:
            change = [data.revision, value(before), value(data)]
            journal = json.dumps(json.loads(journal) + [change]).encode()
        if seq > 4:
            restored = reopen(snapshot(root, queue), journal, policy)
            check(restored == (root, queue), "intermediate restart")
            root, queue = restored

    check(queue[0] == Intent(0, 5, "conditional", 8, 256, 8), "arrival")
    check(json.loads(root.receipts) == [[4, 6], [[], []], []], "gap")
    if rollback:
        root = root._replace(generation=queue[0].generation)
    return snapshot(root, queue), journal


def drain(root, queue, transition=issue):
    fifth, sixth = queue
    root, reply = transition(root, fifth, "generation")
    conditional = root
    check(transition(root, fifth, "generation") == (root, reply), "duplicate")
    root = ack(root, 0, 5)
    check(transition(root, fifth, "generation") == (root, "retired"), "retired")
    root, following = transition(root, sixth, "generation")
    root = ack(root, 0, 6)
    check(transition(root, fifth, "generation") == (root, "retired"), "late")
    check(json.loads(root.receipts) == [[6, 6], [[], []], []], "retirement")
    return reply, conditional, following, root


def run(path, policy, rollback):
    baseline = s["replay"](path, "generation")
    image, journal = prepare(path, policy, rollback)
    root, queue = reopen(image, journal, policy)
    neighbors = path.count("N")
    target = 256 if path in ("NN", "TR") else 512
    check(root.data == canonical(target, 10, neighbors), "before drain")
    check(queue[1] == Intent(0, 6, "T", 9, 256 if path[0] == "N" else 512,
                             8 + int(path[0] == "T")), "following intent")
    reply, first, following, final = drain(root, queue)
    stale = policy == "trust" and rollback and path != "NN"
    check((reply != baseline) == stale, "decision")
    apply = path == "NN" or stale
    generation = 8 if stale else 10 - neighbors
    check(root.generation == generation, "recovery")
    revision = 10 + int(apply)
    target *= 2 if apply else 1
    check(reply == ("applied" if apply else "conflict", revision, target), "reply")
    check(first.data == canonical(target, revision, neighbors), "conditional data")
    check(first.generation == generation + int(apply), "conditional counter")
    check(following == ("applied", revision + 1, target * 2), "following reply")
    check(final.data == canonical(target * 2, revision + 1, neighbors), "final data")
    check(final.generation == first.generation + 1, "final counter")
    return dict(matches=reply == baseline, generation=root.generation,
                decision=reply[0], final=value(final.data))


def experiment():
    return {policy: {mode: {p: run(p, policy, mode == "rollback") for p in s["paths"]}
                     for mode in ("intact", "rollback")}
            for policy in ("trust", "rebuild")}


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

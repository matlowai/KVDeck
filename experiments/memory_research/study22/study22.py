"""Serialized synthetic replay of conditional edits across target restoration."""
from collections import Counter
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

prior = run_path(str(Path(__file__).resolve().parents[1] / "study21" / "study21.py"))
base, value, canonical = prior["base"], prior["value"], prior["canonical"]
paths = ("NN", "TR", "NT", "TN")
arms = ("generation", "value", "fixed")


class Root(NamedTuple):
    data: tuple
    generation: int
    receipts: bytes


class Intent(NamedTuple):
    client: int
    seq: int
    action: str
    parent: int
    observed: int
    generation: int


def check(ok, reason):
    if not ok:
        raise AssertionError(reason)


def initial():
    return Root(canonical(1, 0, 0), 0, base["initial"]()[1])


def issue(root, request, arm):
    data, generation, blob = root
    marks, pending, rows = json.loads(blob)
    if request.seq <= marks[request.client]:
        return root, "retired"
    key = f"{request.client}.{request.seq}"
    for saved, payload, answer in rows:
        if saved == key:
            if payload != list(request):
                raise ValueError("changed intent")
            return root, tuple(answer)

    matches = {
        "generation": generation == request.generation,
        "value": value(data) == request.observed,
        "fixed": data.revision == request.parent,
    }
    action = request.action
    status = "applied"
    if action == "conditional" and not matches[arm]:
        status = "conflict"
    elif action == "N":
        data = data._replace(neighbor=data.neighbor + 1, revision=data.revision + 1)
    elif action in ("T", "R", "conditional"):
        new = request.observed if action == "R" else data.caller[1]
        data, _ = prior["edit"](data, data.revision, 5, data.source[5:-4],
                                str(new).encode())
        generation += int(data.source != root.data.source)
    else:
        raise ValueError("unknown action")
    answer = status, data.revision, value(data)
    rows.append([key, request, answer])
    return Root(data, generation, base["encode"]([marks, pending, rows])), answer


def ack(root, client, seq):
    image, receipts = base["acknowledge"](
        ((root.data, root.generation), root.receipts), client, seq, "prefix", Counter())
    return Root(*image, receipts)


def replay(path, arm, transition=issue):
    if path not in paths or arm not in arms:
        raise ValueError("unknown replay")
    root = initial()
    queue = []
    target, revision, neighbor = 1, 0, 0
    generations = []
    for event, client, seq in base["schedule"](6):
        if event == "ack":
            if client or seq <= 4:
                root = ack(root, client, seq)
            continue
        mark = json.loads(root.receipts)[0][client]
        if seq - mark > 4:
            action = "conditional" if seq == 5 else "T"
            queue.append(Intent(client, seq, action, root.data.revision,
                                value(root.data), root.generation))
            continue
        action = "T" if seq <= 4 else path[seq - 5]
        request = Intent(client, seq, action, revision, 256, root.generation)
        root, answer = transition(root, request, arm)
        if action == "N":
            neighbor += 1
        else:
            target = 256 if action == "R" else target * 2
        revision += 1
        check(answer == ("applied", revision, target), "intervening reply")
        check(root.data == canonical(target, revision, neighbor), "intervening data")
        generations.append(root.generation)

    fifth, sixth = queue
    check(fifth == Intent(0, 5, "conditional", 8, 256, 8), "arrival")
    check(json.loads(root.receipts) == [[4, 6], [[], []], []], "gap closure")
    # Score from event history before inspecting the counter for missed updates.
    expected = {"generation": ("NN",), "value": ("NN", "TR"), "fixed": ()}
    apply = path in expected[arm]
    root, reply = transition(root, fifth, arm)
    check(reply[0] == ("applied" if apply else "conflict"), "wrong decision")
    check(generations == list(range(1, 9)) +
          [8 + i - path[:i].count("N") for i in (1, 2)], "generation drift")
    if apply:
        target *= 2
        revision += 1
    generation = 10 - neighbor + int(apply)
    check(reply[1:] == (revision, target), "conditional reply")
    check(root.data == canonical(target, revision, neighbor), "conditional data")
    check(root.generation == generation, "conditional generation")
    check(transition(root, fifth, arm) == (root, reply), "retained retry")
    root = ack(root, 0, 5)
    check(transition(root, fifth, arm) == (root, "retired"), "retired retry")
    root, last = transition(root, sixth, arm)
    check(last == ("applied", revision + 1, target * 2), "following reply")
    root = ack(root, 0, 6)
    check(root.data == canonical(target * 2, revision + 1, neighbor), "following data")
    check(root.generation == generation + 1, "following generation")
    check(json.loads(root.receipts) == [[6, 6], [[], []], []], "final retirement")
    check(transition(root, fifth, arm) == (root, "retired"), "late retry")
    return reply


def omit_updates(root, request, arm):
    after, answer = issue(root, request, arm)
    if request.client == 1 and request.seq in (5, 6) and request.action in ("T", "R"):
        after = after._replace(generation=root.generation)
    return after, answer


def experiment():
    results = {arm: {path: replay(path, arm) for path in paths} for arm in arms}
    try:
        replay("TR", "generation", omit_updates)
    except AssertionError as error:
        if str(error) != "wrong decision":
            raise
        results["missing_updates"] = str(error)
    else:
        raise AssertionError("missed restoration fault")
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

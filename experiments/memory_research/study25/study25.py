"""Synthetic commit receipts outside the restart image."""
import json
from pathlib import Path
from runpy import run_path

full = run_path(str(Path(__file__).resolve().parents[1] / "study24" / "study24.py"))
s, codec = full["base"], full["prior"]
check, value = s["check"], s["value"]


def advance(receipt, revision):
    previous = json.loads(receipt)
    check(type(previous) is int and revision == previous + 1, "receipt gap")
    return json.dumps(revision).encode()


def guarded(image, journal, receipt):
    if not isinstance(receipt, bytes):
        return None
    try:
        committed = json.loads(receipt)
    except ValueError:
        return None
    state = full["recover"](image, journal)
    if state is None or type(committed) is not int:
        return None
    return state if state[0].data.revision == committed else None


def capture(path):
    # Freeze each prefix immediately before the next intervening commit.
    reference, journal, baseline = full["fixture"](path)
    rows = json.loads(journal)
    root, queue, receipt = s["initial"](), [], b"0"
    images, receipts = {}, {}

    def freeze():
        rev = root.data.revision
        image = codec["snapshot"](root, queue)
        log = json.dumps(rows[:rev]).encode()
        check(guarded(image, log, receipt) == (root, queue), "prefix round trip")
        images[rev] = image, log

    for event, client, seq in s["base"]["schedule"](6):
        if event == "ack":
            if client or seq <= 4:
                root = s["ack"](root, client, seq)
            continue
        if client == 0 and seq > 4:
            action = "conditional" if seq == 5 else "T"
            queue.append(s["Intent"](client, seq, action, root.data.revision,
                                     value(root.data), root.generation))
            continue
        if seq > 4:
            freeze()
        action = "T" if seq <= 4 else path[seq - 5]
        intent = s["Intent"](client, seq, action, root.data.revision, 256,
                             root.generation)
        root, reply = s["issue"](root, intent, "generation")
        check(reply[0] == "applied", "commit")
        receipt = advance(receipt, reply[1])
        receipts[reply[1]] = receipt
    freeze()
    check(images[10][0] == codec["prepare"](path, "trust", False)[0], "current")
    return images, receipts, baseline, reference


def resume(state):
    if state is None:
        return "blocked"
    root, queue = state
    if root.data.revision < 10 and json.loads(root.receipts)[0][0] == 0:
        # Deliver the outstanding acknowledgements for earlier writes only.
        for seq in (3, 1):
            root = s["ack"](root, 0, seq)
    check(json.loads(root.receipts)[0][0] == 4, "window")
    after, answer = s["issue"](root, queue[0], "generation")
    check(s["issue"](after, queue[0], "generation") == (after, answer), "retry")
    return answer[0]


def experiment():
    results = []
    for path in s["paths"]:
        images, receipts, baseline, reference = capture(path)
        for rev in (10, 9, 8):
            pair = images[rev]
            old = full["recover"](*pair)
            safe = guarded(*pair, receipts[10])
            row = dict(history=path, revision=rev, expected=baseline[0])
            if rev == 10:
                for name, state in (("coverage", old), ("guard", safe)):
                    row[name] = full["score"](path, state, baseline)
                    check(row[name] == baseline[0], "current decision")
                row["delayed"] = [resume(guarded(*pair, receipts[r])) for r in (9, 8)]
                check(row["delayed"] == ["blocked"] * 2, "false stop control")
            else:
                check(safe is None, "lag admitted")
                row["guard"] = resume(safe)
                row["coverage"] = resume(old)
                row["joint"] = resume(guarded(*pair, receipts[rev]))
                expected = "applied" if rev == 8 or path[0] == "N" else "conflict"
                check(row["coverage"] == row["joint"] == expected, "prefix decision")
            results.append(row)
        if path == "TR":
            fields = json.loads(reference)
            fields[1] = 8
            mixed = json.dumps(fields).encode(), images[8][1]
            state = full["recover"](*mixed)
            answer, _, _, final = full["drain"](*state)
            check(answer == ("applied", 9, 512) and value(final.data) == 1024,
                  "mixed stale control")
            check(guarded(*mixed, receipts[10]) is None, "mixed admitted")
            results.append(dict(history="mixed TR", coverage=answer[0], guard="blocked"))
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

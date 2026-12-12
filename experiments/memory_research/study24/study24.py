"""Compare two serialized journals under revision loss and counter rollback."""
import json
from pathlib import Path
from runpy import run_path

prior = run_path(str(Path(__file__).resolve().parents[1] / "study23" / "study23.py"))
base = prior["s"]
check, value, drain = prior["check"], prior["value"], prior["drain"]
losses = ((), (9,), (10,), (9, 10))


def point(data):
    return [value(data), data.neighbor]


def project(rows):
    return json.dumps([[rev, a, b] for rev, (a, _), (b, _) in rows if a != b]).encode()


def fixture(path):
    rows = []

    def record(root, request, arm):
        after, answer = prior["issue"](root, request, arm)
        if root.data.revision < 10:
            rows.append([after.data.revision, point(root.data), point(after.data)])
        return after, answer

    baseline = base["replay"](path, "generation", record)
    image, old = prior["prepare"](path, "rebuild", True)
    check(project(rows) == old, "control projection")
    check(json.loads(image)[3] == 8, "rollback")
    return image, json.dumps(rows).encode(), baseline


def recover(image, journal):
    root, queue = prior["reopen"](image, None, "trust")
    rows = json.loads(journal)
    if len(rows) != root.data.revision:
        return None
    previous = [1, 0]
    changes = 0
    for index, (revision, before, after) in enumerate(rows, 1):
        if revision != index or before != previous:
            return None
        if before[0] != after[0]:
            if before[1] != after[1]:
                return None
            changes += 1
        elif after[1] != before[1] + 1:
            return None
        previous = after
    if previous != point(root.data):
        return None
    return root._replace(generation=changes), queue


def control(image, rows):
    try:
        return prior["reopen"](image, project(rows), "rebuild")
    except AssertionError as error:
        if str(error) not in ("broken journal", "journal endpoint"):
            raise
        return None


def score(path, recovered, baseline, stale=False):
    if recovered is None:
        check(not stale, "missing stale control")
        return "blocked"
    root, queue = recovered
    neighbors = path.count("N")
    target = 256 if path in ("NN", "TR") else 512
    generation = 8 if stale else 10 - neighbors
    check(root.generation == generation, "counter")
    check(root.data == prior["canonical"](target, 10, neighbors), "restart")
    reply, first, following, final = drain(root, queue)
    expected = ("applied", 11, 512) if stale else baseline
    check(reply == expected, "decision")
    _, revision, target = expected
    generation += int(reply[0] == "applied")
    check(first.data == prior["canonical"](target, revision, neighbors)
          and first.generation == generation, "conditional state")
    check(following == ("applied", revision + 1, target * 2), "following")
    check(final.data == prior["canonical"](target * 2, revision + 1, neighbors)
          and final.generation == generation + 1, "final state")
    return "stale" if stale else reply[0]


def experiment():
    results = []
    for path in base["paths"]:
        image, journal, baseline = fixture(path)
        for missing in losses:
            rows = [r for r in json.loads(journal) if r[0] not in missing]
            old = control(image, rows)
            stale = path == "TR" and missing == (9, 10)
            sparse = score(path, old, baseline, stale)
            restored = recover(image, json.dumps(rows).encode())
            check((restored is None) == bool(missing), "coverage gate")
            full = score(path, restored, baseline)
            if not missing:
                check(full == sparse == baseline[0], "intact")
            results.append(dict(history=path, missing=missing, expected=baseline[0],
                                sparse=sparse, full=full))
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

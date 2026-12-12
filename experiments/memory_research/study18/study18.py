"""Synthetic single-writer recovery with an atomic data and receipt root."""
from collections import Counter
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

previous = run_path(str(Path(__file__).resolve().parents[1] / "study17" / "study17.py"))
read, publish = previous["reopen"], previous["publish"]
canonical, check = previous["canonical"], previous["check"]


class Root(NamedTuple):
    image: tuple
    records: tuple = ()


class Conflict(ValueError):
    pass


def submit(root, request, meter, granular=False):
    """Yield phase, surviving root and delivered reply. Charge on consumption."""
    key, parent, action = request
    if type(key) is not str or type(parent) is not int or type(action) is not str:
        raise ValueError("invalid request")
    base = read(root.image)
    meter["opens"] += 1
    for record in reversed(root.records):
        meter["probes"] += 1
        meter["decoded_bytes"] += len(record)
        saved, version, intent, revision, result = json.loads(record)
        if saved == key:
            if (version, intent) != (parent, action):
                raise Conflict("changed request")
            meter["hits"] += 1
            yield "ack", root, (revision, result)
            return
    if action != "double":
        raise ValueError("unsupported action")
    if base.caller[1] == 0:
        raise ValueError("doubling must change the setting")
    charged = False
    for phase, image, work in publish(root.image, parent, 5, base.source[5:-4],
                                      str(base.caller[1]).encode(), granular):
        if not charged:
            meter["built_states"] += work
            charged = True
        if phase == "root":
            value = read(image)
            reply = value.revision, int(value.source[5:-4])
            record = json.dumps([*request, *reply], separators=(",", ":")).encode()
            meter["encoded_bytes"] += len(record)
            root = Root(image, root.records + (record,))
        yield phase, Root(image, root.records), reply if phase == "ack" else None


def finish(root, request, meter):
    _, final, reply = list(submit(root, request, meter))[-1]
    return final, reply


def parents():
    image = previous["Image"](0, (canonical(b"rate=1;end"),))
    for start, old, new, target in previous["STEPS"]:
        before = read(image)
        for phase, snap, _ in publish(image, before.revision, start, old, new):
            if phase == "ack":
                image = snap
            expected = canonical(b"rate=" + target + b";end",
                                 before.revision + (old != new))
            check(read(snap) == (expected if phase in ("root", "ack") else before))
            yield Root(snap)


def baseline(image, parent, refresh, meter):
    for _ in range(2):
        version = read(image).revision if refresh else parent
        try:
            _, image, cost = list(previous["double"](image, version))[-1]
        except ValueError as error:
            check(not refresh and str(error) == "stale parent")
            meter["fixed_rejections"] += 1
        else:
            meter["blind_states" if refresh else "fixed_states"] += cost
    return read(image)


def expected(number, version):
    return canonical(f"rate={number};end".encode(), version)


def trial(start, phase, root, delivered, meter):
    base = read(start.image)
    p, n = base.revision, int(base.source[5:-4])
    committed = phase in ("root", "ack")
    first = expected(2*n, p+1)
    second = expected(4*n, p+2)
    request = ("a", p, "double")
    answer = (p+1, 2*n)
    check(delivered == (answer if phase == "ack" else None))
    check(read(root.image) == (first if committed else base))
    check(len(root.records) == int(committed))
    check(baseline(root.image, p, False, meter) == first)
    blind = baseline(root.image, p, True, meter)
    check(blind == (expected(8*n, p+3) if committed else second))
    meter["blind_extra_effects"] += blind.revision - first.revision
    meter[phase] += 1
    meter["cuts"] += 1
    initial = meter["built_states"]
    for attempt in range(2):
        prior = root
        root, reply = finish(root, request, meter)
        check(reply == answer and read(root.image) == first and len(root.records) == 1)
        if committed or attempt:
            check(root == prior)
    meter["retry_states"] += meter["built_states"] - initial
    root, reply = finish(root, ("b", p+1, "double"), meter)
    check(reply == (p+2, 4*n) and read(root.image) == second and len(root.records) == 2)
    for conflict in (("a", p, "halve"), ("a", p+2, "double")):
        try:
            finish(root, conflict, meter)
        except Conflict:
            meter["conflicts"] += 1
        else:
            raise AssertionError("reuse accepted")
        check(read(root.image) == second)
    check(finish(root, request, meter) == (root, answer))
    check(sum(map(len, root.records)) == meter["encoded_bytes"])
    # Retaining only the latest reply loses the older result.
    try:
        finish(Root(root.image, root.records[-1:]), request, Counter())
    except ValueError as error:
        check(str(error) == "stale parent")
        meter["lost_after_eviction"] += 1
    else:
        raise AssertionError("eviction control failed")


def experiment():
    totals = {"main": Counter(), "partial": Counter()}
    for start in parents():
        base = read(start.image)
        meter = Counter()
        phases = []
        for phase, root, reply in submit(start, ("a", base.revision, "double"),
                                         meter, True):
            partial = phase.startswith("partial")
            if not partial:
                phases.append(phase)
            branch = meter.copy()
            trial(start, phase, root, reply, branch)
            totals["partial" if partial else "main"].update(branch)
        check(phases == previous["PHASES"])
    check(totals["main"]["cuts"] == 130)
    return totals


if __name__ == "__main__":
    results = experiment()
    results["historical_join"] = previous["prior"]["review"]()["ledger"]["verdict"]
    print(json.dumps(results, sort_keys=True))

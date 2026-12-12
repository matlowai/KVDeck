"""Offline audit of a mounted-first sequence. Inputs are controller summaries."""
from math import isfinite


def require(condition):
    if not condition:
        raise ValueError("incomplete or unmatched diagnostic")


def measure(summary, split):
    builds = ["anchor", "stable", "source0"] if split else ["anchor", "source0"]
    schedule = builds + ["D00", "D01", "C00", "C01", "C10", "source1", "D10"]
    rows = summary["rows"]
    require(summary["case"] == ("split_sequence" if split else "sequence"))
    require(summary["order"] == "DC" and [r["phase"] for r in rows] == schedule)
    require(summary["balanced"] is True and summary["released"] is True)
    require(type(summary["Cutoffs"]) is int and summary["Cutoffs"] == 0)
    fresh = dict(C=0, D=0)
    generated = dict(C=0, D=0)
    wall = dict(C=0, D=0)
    misses = []
    chats = []
    for r in rows:
        name = r["phase"]
        arm = "C" if name.startswith("C") else "D"
        for field in ("fresh", "cached", "logical", "generated"):
            require(type(r[field]) is int and r[field] >= 0)
        require(r["fresh"] + r["cached"] == r["logical"] > 0)
        require(type(r["wall_s"]) in (float, int) and isfinite(r["wall_s"])
                and r["wall_s"] > 0)
        fresh[arm] += r["fresh"]
        generated[arm] += r["generated"]
        wall[arm] += r["wall_s"]
        if name.startswith(("C", "D")):
            require(type(r["correct"]) is bool and r["stop"] == "stop")
            require(0 < r["generated"] <= 65536)
            chats.append(r["generated"])
            if not r["correct"]:
                misses.append(name)
        else:
            require(r["generated"] == 1)
    require(summary["chats"] == 6 and summary["exact"] == 6 - len(misses))
    require(summary["MaxGen"] == max(chats) and summary["MeanGen"] == sum(chats) / 6)
    return dict(fresh=fresh, changed=rows[-2]["fresh"], misses=misses,
                generated=generated, wall_ms={k: round(v*1000, 2) for k, v in wall.items()})


def compare(packed, split, *, matched):
    """Caller verifies revision, question, model, sampling and schedule provenance."""
    require(matched is True)
    old = measure(packed, False)
    new = measure(split, True)
    require(not old["misses"] and old["changed"] == 449
            and old["fresh"] == dict(C=966, D=974))
    delta = {k: new["fresh"][k] - old["fresh"][k] for k in "CD"}
    changed = new["changed"] - old["changed"]
    bounds = changed < 0 and delta["D"] < 0
    return dict(packed=old, split=new, drift=delta, changed_delta=changed,
                other_mounted_delta=delta["D"] - changed,
                excess_delta=delta["D"] - delta["C"], bounds=bounds,
                prediction=bounds and not new["misses"])

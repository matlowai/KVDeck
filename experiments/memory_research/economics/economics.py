"""One serialized, verified C/D edit pair and its ordered readers."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re

_path = Path(__file__).resolve().parents[1] / "coverage" / "coverage.py"
_spec = spec_from_file_location("reader", _path)
reader = module_from_spec(_spec)
_spec.loader.exec_module(reader)
phases = reader.transport.phases
capture = reader.transport.capture

BASE = ("prepare", "chat", "chat", "tools", "publication", "release")
LABELS = ("prepare", "cold", "warm", "tools", "publication", "release")
MEASURES = (*phases.FIELDS, "wall")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def lane(data, arm, manifest):
    check(data["arm"] == arm, "only selected text versus selected KV")
    check(data["verified"] is True, "failed lane")
    rows, spans = data["requests"], data["intervals"]
    receipts = phases.journal(rows, spans)
    n = len(spans) - len(BASE)
    check(n > 0 and tuple(s["phase"] for s in spans) == BASE + ("follow-up",)*n,
          "incomplete phase schedule")
    indexed = {row["request_id"]: row for row in rows}
    for row in rows:
        check(row["arm"] == arm and row["ok"] is True, "failed or foreign request")
    extracted = set()
    costs, chats, reads, builds = [], [], [], []
    for span, receipt in zip(spans, receipts):
        check(span["verified"] is True, "failed phase")
        cost = {k: receipt["counts"][k] for k in phases.FIELDS}
        cost["wall"] = receipt["end"] - receipt["start"]
        costs.append(cost)
        calls = [indexed[key] for key in span["request_ids"]]
        if span["phase"] in ("chat", "follow-up"):
            check(calls and calls[-1].get("kind", "chat") == "chat",
                  "missing terminal call")
            row = calls.pop()
            check(row["finish_reason"] == "stop" and row["cutoff"] is False
                  and row["generated"] > 0 and row["logical"] > 0
                  and re.fullmatch("[0-9a-f]{64}", row["evidence"]),
                  "incomplete chat")
            chats.append(row)
        check(all(r.get("kind") == "extract" for r in calls), "unexpected chat")
        check(arm == "D" or not calls, "unexpected text extraction")
        for call in calls:
            pack = reader.label(call["pack"])
            check(pack not in extracted, "duplicate pack generation")
            extracted.add(pack)
        if arm == "D" and span["phase"] in ("prepare", "publication"):
            planned = manifest[span["phase"]]
            check([(r["pack"], r["logical"]) for r in calls] ==
                  [(reader.label(name), capture.count(size)) for name, size in planned],
                  "missing or unexpected build")
        if span["phase"] == "follow-up":
            check(isinstance(span["reads"], list) and span["reads"], "missing reads")
            reads.append(span["reads"])
            builds.append([(r["pack"], r["logical"]) for r in calls])
    return costs, chats, reads, builds, set(indexed)


def promotions(manifest, reads, builds):
    """Replay first use. Logical charges must already be in the journal."""
    resolver = reader.Resolver(manifest["owner"], manifest["generation"],
                               manifest["current"], manifest["dirty"])
    built = {name for phase in ("prepare", "publication")
             for name, _ in manifest[phase]}
    names = {}
    for name, (members, deferred) in manifest["packs"].items():
        check(deferred is None or name not in built, "already built")
        resolver.register(members, deferred)
        for ref in members:
            names[ref] = reader.label(name)
    charges = []
    for refs, actual in zip(reads, builds, strict=True):
        expected = []
        for ref in refs:
            decision = resolver.resolve(ref, manifest["fallback"].get(ref.path))
            if decision.promotion:
                expected.append((names[ref], decision.promotion))
        check(actual == expected, "promotion mismatch")
        charges.append(sum(cost for _, cost in expected))
    return charges


def total(costs):
    return {k: sum(row[k] for row in costs) for k in MEASURES}


def curve(c, d, key):
    start = len(BASE)
    excess = total(d[:start])[key] - total(c[:start])[key]
    balance = [excess]
    for left, right in zip(c[start:], d[start:], strict=True):
        balance.append(balance[-1] + right[key] - left[key])
    first = next((i for i, value in enumerate(balance) if value <= 0), None)
    return dict(excess=balance, break_even=first, final_saving=-balance[-1])


def analyze(text, mounted, manifest):
    """Return aggregate costs per verified trajectory. Wall uses common ticks."""
    try:
        c, left, reads, _, ids = lane(text, "C", manifest)
        d, right, other, builds, keys = lane(mounted, "D", manifest)
        check(ids.isdisjoint(keys), "request reused")
        for field in ("model", "policy", "budget", "cache_schedule",
                      "clock_unit", "task", "outcome"):
            check(reader.label(text[field]) == mounted[field], "unmatched controls")
        check(len(reads) == len(other) == capture.count(manifest["reader_count"]),
              "reader count")
        for a, b in zip(left, right, strict=True):
            check(capture.matched(a, b), "unmatched rendering")
        check(left[0]["evidence"] == left[1]["evidence"]
              and left[0]["logical"] == left[1]["logical"], "changed warm repeat")
        check(reads == other, "reader order")
        for groups in (reads, other):
            for group in groups:
                for ref in group:
                    check(isinstance(ref, reader.Ref), "invalid reference")
                    capture.count(ref.generation)
        charges = promotions(manifest, reads, builds)
        result = {}
        for arm, costs in (("C", c), ("D", d)):
            result[arm] = dict(zip(LABELS, costs))
            result[arm].update(readers=costs[len(BASE):], total=total(costs))
        return dict(costs=result, promotion_logical=charges,
                    fresh=curve(c, d, "fresh"), wall=curve(c, d, "wall"))
    except (KeyError, AttributeError, TypeError, IndexError):
        raise ValueError("malformed or missing evidence") from None

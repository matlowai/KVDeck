"""Offline reconciliation of a single serialized stream of capture receipts."""

PHASES = ("prepare", "chat", "tools", "publication", "release", "follow-up")
COUNTERS = {
    "admitted": "requests_admitted_total",
    "completed": "requests_completed_total",
    "fresh": "prefill_tokens_total",
    "cached": "cache_reused_tokens_total",
    "generated": "generated_tokens_total",
}
FIELDS = ("logical", "fresh", "cached", "generated")


class Unattributable(ValueError):
    """The evidence cannot support an exact phase assignment."""


def require(condition, reason):
    if not condition:
        raise Unattributable(reason)


def number(row, key):
    value = row.get(key)
    require(type(value) is int and value >= 0, "missing or invalid " + key)
    return value


def identity(value):
    require(isinstance(value, str) and value.strip(), "missing request identity")
    return value


def usage(row):
    counts = {key: number(row, key) for key in FIELDS}
    require(counts["logical"] == counts["fresh"] + counts["cached"],
            "inconsistent request split")
    kind = row.get("kind", "chat")
    require(kind in ("chat", "extract"), "unknown request kind")
    if kind == "extract":
        body = number(row, "body")
        primer = number(row, "primer")
        sentinel = number(row, "sentinel")
        require(sentinel == 1 and counts["generated"] == 1 and
                counts["logical"] == body + primer + sentinel,
                "inconsistent extraction")
    if "output" in row:
        require(number(row, "output") == counts["generated"], "output mismatch")
    return dict(counts, admitted=1, completed=int(kind == "chat"))


def snapshot(metrics):
    require(isinstance(metrics, dict) and set(COUNTERS.values()) <= metrics.keys(),
            "missing snapshot counters")
    return {k: number(metrics, k) for k in metrics if k.endswith("_total")}


def reconcile(interval, pending):
    phase = interval.get("phase")
    require(phase in PHASES, "unknown phase")
    start, end = number(interval, "start"), number(interval, "end")
    require(start < end, "empty or reversed interval")
    before, after = snapshot(interval.get("before")), snapshot(interval.get("after"))
    require(before.keys() == after.keys(), "counter schema changed")
    delta = {key: after[key] - value for key, value in before.items()}
    require(min(delta.values()) >= 0, "counter reset")
    for key in ("requests_cancelled_total", "requests_failed_total"):
        require(delta.get(key, 0) == 0, "unsuccessful request")

    ids = interval.get("request_ids")
    require(isinstance(ids, list), "missing request list")
    totals = dict.fromkeys((*COUNTERS, "logical"), 0)
    cursor = start
    for key in ids:
        row = pending.pop(identity(key), None)
        require(row is not None, "unknown or reused request")
        require(row.get("phase", phase) == phase, "phase mismatch")
        kind = row.get("kind", "chat")
        require(phase == "follow-up" or
                (phase in ("prepare", "publication") and kind == "extract") or
                (phase == "chat" and kind == "chat"),
                "request kind incompatible with phase")
        left, right = number(row, "start"), number(row, "end")
        require(cursor <= left < right <= end, "overlapping or misplaced request")
        cursor = right
        for field, value in usage(row).items():
            totals[field] += value
    for field, counter in COUNTERS.items():
        require(totals[field] == delta[counter], "unexplained " + field)
    return dict(phase=phase, start=start, end=end, counts=totals, counters=delta)


def journal(requests, intervals):
    """Return aggregate receipts only after the entire supplied span reconciles."""
    pending = {}
    for row in requests:
        key = identity(row.get("request_id"))
        require(key not in pending, "duplicate request")
        pending[key] = row

    receipts = []
    previous = None
    for interval in intervals:
        receipt = reconcile(interval, pending)
        if previous is not None:
            require(previous["end"] == receipt["start"], "interval overlap or gap")
            require(snapshot(previous["after"]) == snapshot(interval["before"]),
                    "discontinuous counters")
        receipts.append(receipt)
        previous = interval
    require(receipts and not pending, "empty journal or unassigned requests")
    return receipts

"""Offline composition check. Only synthetic fixtures can enter the screen."""
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
from importlib.util import module_from_spec, spec_from_file_location


folder = Path(__file__).resolve().parents[1] / "screen"
spec = spec_from_file_location("screen", folder / "screen.py")
gate = module_from_spec(spec)
spec.loader.exec_module(gate)
with patch.dict(sys.modules, screen=gate):
    fixture = runpy.run_path(str(folder / "test_screen.py"))["fixture"]
economics = gate.economics
reader = economics.reader
transport = reader.transport


def parse(row, revisions, fault):
    start, end = row["start"], row["end"]
    evidence = dict(messages=["read", revisions], revisions=revisions, tools=["read"],
                    template="plain", positions=list(range(8)), tokens=list(range(8)),
                    sampling=dict(seed=1))
    if fault == "position":
        evidence["positions"][-1] += 1
    usage = dict(prompt_tokens=8, completion_tokens=2)
    if fault != "unknown":
        usage["prompt_tokens_details"] = dict(cached_tokens=row["cached"])
    reason = "length" if fault == "cutoff" else "stop"
    event = dict(choices=[dict(delta=dict(content="ok"), finish_reason=reason)],
                 usage=usage)
    lines = [(end, b"data: " + json.dumps(event).encode())]
    if fault != "truncated":
        lines.append((end, b"data: [DONE]"))
    return transport.record(row["arm"], row["request_id"], evidence,
                            start, lines, row["phase"])


def build(fault=None):
    plan, data = fixture()
    replay = data["parity"]
    for arm in "CD":
        lane = replay[arm]
        rows = {r["request_id"]: r for r in lane["requests"]}
        for span in lane["intervals"]:
            reads = span.get("reads")
            if reads and fault == "stale":
                reads[0] = reads[0]._replace(revision="old")
            revisions = [list(ref) for ref in reads] if reads else ["base"]
            for index, key in enumerate(span["request_ids"]):
                row = rows[key]
                if row.get("kind") == "extract":
                    if fault == "promotion" and reads:
                        row["pack"] = "other"
                    continue
                parsed = parse(row, revisions, fault if arm == "D" and reads else None)
                row.clear()
                row.update(parsed, ok=True)
                span["request_ids"][index] = parsed["request_id"]
    if fault == "substitution":
        for arm in "CD":
            replay[arm]["model"] = "substitute"
    if fault == "counter":
        replay["D"]["intervals"][-1]["after"]["prefill_tokens_total"] += 1
    if fault == "isolation":
        data["safety"]["private_canary"] = False
    if fault == "overwrite":
        pair = data["pairs"][-1]
        pair["D"]["world"]["after_generators"] = False
        pair["D"]["verified"] = False
        pair["reviewed"] = True
    return plan, data


def assess(fault=None):
    if fault is not None and fault not in CONTROLS:
        raise ValueError("unknown control")
    # Freeze a separate intact reference before introducing any damage.
    plan, reference = build()
    plan["replay_digest"] = economics.capture.digest(reference["parity"])
    try:
        _, data = build(fault)
    except ValueError:
        return dict(accepted=False, stage="stream")
    replay = data["parity"]
    try:
        costs = economics.analyze(replay["C"], replay["D"], replay["manifest"])
    except economics.phases.Unattributable:
        return dict(accepted=False, stage="journal")
    except ValueError:
        return dict(accepted=False, stage="replay")
    result = gate.screen(plan, data)
    return dict(accepted=result["ready"], stage="screen", reasons=result["reasons"],
                common=result.get("common"), fresh=costs["fresh"], wall=costs["wall"],
                promotions=costs["promotion_logical"])


CONTROLS = dict(truncated="stream", counter="journal", unknown="journal",
                position="replay", cutoff="replay", stale="replay",
                promotion="replay", isolation="screen", overwrite="screen",
                substitution="screen")


def history():
    path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
    if "REPLAY_LEDGER" not in os.environ and not path.exists():
        return "absent"
    data = json.loads(path.read_text(), object_pairs_hook=transport._unique)
    summary = reader.replay(data)
    if any(data[k]["verified"] is not False for k in ("pi", "kvdeck")):
        raise ValueError("unexpected history")
    return dict(verified=0, lanes=2, deferred=summary["deferred_logical"],
                missing=summary["fallback_required"])


def main():
    good = assess()
    bad = {name: assess(name) for name in CONTROLS}
    passed = good["accepted"] and all(
        not row["accepted"] and row["stage"] == CONTROLS[name]
        for name, row in bad.items())
    try:
        historical = history()
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        historical = "invalid"
        passed = False
    print(json.dumps(dict(synthetic=good, rejected_at={
        name: row["stage"] for name, row in bad.items() if not row["accepted"]},
        historical=historical, checks_passed=passed, release="blocked")))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())

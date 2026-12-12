"""Independent fresh-reader sensitivity check. No source changes or swaps."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import answer, complete, request, require
from verify import read, validate


# Hold the existing space and every other token fixed. Re-encoding the entire
# string instead could merge a letter with that space and change sequence length.
MARKERS = {"5": 20, "8": 23, "A": 32, "B": 33}


def design():
    cases = read("transfer.json")["cases"]
    for i, case in enumerate(cases[::2]):
        for j in range(3):
            k = (i*3+j) % 4
            for marker in ("58AB"[k:] + "58AB"[:k]):
                tape = case["tape"].copy()
                require(tape[7] == 20, "unexpected original marker")
                tape[7] = MARKERS[marker]
                work = case["work"].replace("export label: 5", "export label: "+marker, 1)
                variant = dict(case, work=work, tape=tape, middle=[], separator="", label=None)
                name = f"{case['family']}_{j}_{marker}"
                yield i, variant, marker, (name, j, None, None)


def audit():
    observed = read("marker_results.json")
    original = read("transfer_results.json")
    require(len(observed) == 36, "incomplete sensitivity analysis")
    totals = Counter()
    pairs = {}
    for row, (i, case, label, condition) in zip(observed, design(), strict=True):
        _, j, _, _ = condition
        require(row["marker_id"] == MARKERS[label] and row["label"] == label and
                row["family"] == case["family"] and row["index"] == j, "marker mismatch")
        passed, _ = validate(case, row, condition, strict=True)
        numerical = label.isdigit()
        totals["digit" if numerical else "letter"] += int(passed)
        pairs.setdefault((i, j), {})[label] = row["answer"] - 15
        if numerical:
            prior = original[i*2+int(label == "8")]["rows"][j]
            totals["reproduced"] += int(row["answer"] == prior["answer"])
            totals["copied"] += int(row["answer"] == MARKERS[label])
            totals["wrong_copy"] += int(not passed and row["answer"] == MARKERS[label])
    for pair in pairs.values():
        totals["digit_changes"] += int(pair["5"] != pair["8"])
        totals["letter_changes"] += int(pair["A"] != pair["B"])
    gen = [r["completion"] for r in observed]
    print(dict(totals), "MeanGen", statistics.mean(gen), "MaxGen", max(gen), "Cutoffs 0")


def replay(port, output):
    api = lambda route, body=None: request(port, route, body)
    model, = api("v1/models")["data"]
    require(model["id"] == "WARMIND-Qwen4-35B-A3B-DUO" and model["max_model_len"] >= 70000,
            "unexpected model or context length")
    require(not api("v1/kv/bricks")["bricks"], "dedicated empty registry required")
    with output.open("x") as stream:
        rows = []
        for group in range(3):
            keys = []
            try:
                for i, case, label, condition in design():
                    if i != group:
                        continue
                    if not keys:
                        for block in case["blocks"]:
                            keys.append("marker_" + uuid.uuid4().hex)
                            result = api("v1/kv/extract", dict(brick_id=keys[-1], body_tokens=block["ids"],
                                         core_parameters={"steering_scale": 0.0}))
                            require(result["orig_pos_offset"] == 0 and result["n_tokens"] == 256,
                                    "wrong source geometry")
                    row = complete(api, model["id"], keys, case, condition)
                    row.update(family=case["family"], index=condition[1], label=label,
                               marker_id=MARKERS[label])
                    rows.append(row)
            finally:
                present = {x["brick_id"] for x in api("v1/kv/bricks")["bricks"]}
                owned = sorted(present.intersection(keys))
                if owned:
                    api("v1/kv/evict", dict(brick_ids=owned, delete_files=False))
                require(not api("v1/kv/bricks")["bricks"], "remaining registry entries")
        json.dump(rows, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if opts.port is None and opts.output is None:
        audit()
    elif opts.port and opts.output:
        replay(opts.port, opts.output)
    else:
        parser.error("live runs need both --port and --output")

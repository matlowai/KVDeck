"""Recalculate published results offline with Python 3.10 or later."""
import collections
import json
import math
from pathlib import Path
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import answer, digest, require, letter_case


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def validate(case, row, condition, *, strict):
    name, old, action, trigger = condition
    require(name == row["name"], "case order changed")
    require(row["finish"] == "stop", "cutoff or incomplete request")
    require(row["forced_sha256"] == digest(case["tape"]), "forced prefix changed")
    if case["middle"]:
        require(row["middle_sha256"] == digest(case["middle"]), "separator changed")
        base = 32 if isinstance(case["label"], str) else 15
        require(base <= row["recall"] < base + 10, "missing recall token")
    length = len(case["tape"]) + len(case["middle"]) + 1 + int(bool(case["middle"]))
    require(length == row["emitted"] and 15 <= row["answer"] <= 24, "invalid output")
    require(row["completion"] == row["engine"], "counter mismatch")
    if strict:
        require(row["completion"] == length + 1, "unexpected generation count including EOS")
    if action:
        require(trigger <= row["generated_at_swap"] <= len(case["tape"]), "late or missing swap")
        require(row["cursor"] == len(case["prompt"]) + 256 + row["generated_at_swap"] - 1,
                "unexpected pending token count")
        require(math.isfinite(row["swap_ms"]) and row["swap_ms"] >= 0, "invalid swap time")
    else:
        require(row["cursor"] is None and row["generated_at_swap"] is None, "unexpected intervention")
    require(len(row["logp"]) == 3 and all(math.isfinite(x) and -9999 < x <= 0 for x in row["logp"]),
            "incomplete score vector")
    target = 2 if action == "change" else old
    correct = (row["answer"] - 15 == answer(case, target))
    if isinstance(case["label"], str):
        recall = row["recall"] == {"A": 32, "B": 33}[case["label"]]
    else:
        recall = case["label"] is None or row["recall"] - 15 == case["label"]
    return correct, recall


def pilot():
    case, = read("pilot.json")["cases"]
    before, after = read("cursor.json"), read("drain.json")
    require(len(before["rows"]) == len(after["rows"]) == len(case["rows"]) == 23, "incomplete pair")
    for field in ("model", "scale", "mtp", "concurrency", "core_sha256"):
        require(before[field] == after[field], field)
    for left, right in zip(before["rows"], after["rows"]):
        for field in ("name", "cursor", "generated_at_swap", "forced_sha256"):
            require(left[field] == right[field], "unmatched intervention")
    for study in (before, after):
        passed, gen, times = 0, [], []
        for row, condition in zip(study["rows"], case["rows"]):
            correct, _ = validate(case, row, condition, strict=study is after)
            passed += correct
            gen.append(row["completion"])
            if condition[2] == "change" and condition[1] != 2:
                times.append(row["swap_ms"])
        require(len(times) == 8, "expected eight replacements")
        print(study["commit"][:8], f"{passed}/23", "MeanGen", round(statistics.mean(gen), 3),
              "MaxGen", max(gen), "Cutoffs 0", "median resident swap ms", round(statistics.median(times), 3))


def transfer(reports, letters=False):
    cases = read("transfer.json")["cases"]
    if letters:
        cases = [letter_case(c) for c in cases]
    require(len(reports) == len(cases) == 6, "incomplete study")
    total = collections.Counter()
    by_type = collections.defaultdict(collections.Counter)
    for case, report in zip(cases, reports):
        require(len(report["rows"]) == len(case["rows"]) == 12, "incomplete case")
        scores = {}
        endpoints = collections.defaultdict(set)
        for row, condition in zip(report["rows"], case["rows"]):
            outcome = validate(case, row, condition, strict=True)
            name, old, action, _ = condition
            scores[name] = all(outcome)
            kind = "reference"
            if action:
                phase = name.split("_")[0]
                endpoints[phase].add(row["cursor"])
                kind = phase + ("_edit" if old != 2 else "_control")
            elif old == 3:
                kind = "reader"
            for c in (total, by_type[kind]):
                c.update(n=1, arithmetic=int(outcome[0]), recall=int(outcome[1]), both=int(all(outcome)))
        comparisons = []
        for phase, cursors in endpoints.items():
            for letter in "ab":
                controls = ["original_" + letter, "current", "independent_reader",
                            phase + "_same", phase + "_pause"]
                eligible = len(cursors) == 1 and all(scores[k] for k in controls)
                total["interpretable_edits"] += int(eligible)
                total["interpretable_pass"] += int(eligible and scores[phase + "_change_" + letter])
                comparisons.append(str(int(scores[phase + "_change_" + letter])) if eligible else "?")
        print(case["family"], case["label"], "both", sum(scores.values()), "of 12",
              "qualified outcomes in run order", "".join(comparisons))
    print(dict(total))
    for key in sorted(by_type):
        print(key, dict(by_type[key]))
    gen = [r["completion"] for report in reports for r in report["rows"]]
    print("MeanGen", statistics.mean(gen), "MaxGen", max(gen), "Cutoffs 0")


if __name__ == "__main__":
    pilot()
    if (ROOT / "transfer_results.json").exists():
        transfer(read("transfer_results.json"))

    if (ROOT / "numeric_repeat.json").exists():
        print("Numeric repeat with all digit scores")
        transfer(read("numeric_repeat.json"))
    if (ROOT / "letter_results.json").exists():
        print("Exploratory letter follow-up")
        transfer(read("letter_results.json"), letters=True)

"""Compare emitted arithmetic digits with the highest raw score over all digits."""
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import read, validate
from run import answer, letter_case, require


def pair_comparison(digits, letters, original):
    cases = read("transfer.json")["cases"]
    require(len(cases) == len(digits) == len(letters) == len(original) == 6, "missing case")
    groups = {}
    paired = Counter()
    for source, first, second, prior in zip(cases, digits, letters, original):
        letter = letter_case(source)
        require(len(first["rows"]) == len(second["rows"]) == len(prior["rows"]) ==
                len(source["rows"]) == 12, "missing condition")
        for condition, left, right, baseline in zip(source["rows"], first["rows"],
                                                    second["rows"], prior["rows"]):
            name, index, action, _ = condition
            kind = name.split("_")[0] if action else "fresh"
            if action:
                kind += "_edit" if index != 2 else "_control"
            validate(source, baseline, condition, strict=True)
            same = left["cursor"] == right["cursor"]
            paired["matched_cursor"] += int(same)
            paired["numeric_reproduced"] += int(left["answer"] == baseline["answer"])
            paired["numeric_scores_identical"] += int(left["logp"] == baseline["logp"])
            correct = answer(source, 2 if action == "change" else index)
            for tag, case, row in (("digits", source, left), ("letters", letter, right)):
                emitted_ok, retained = validate(case, row, condition, strict=True)
                scores = row["digit_logp"]
                require(len(scores) == 10 and all(math.isfinite(v) and -9999 < v <= 0 for v in scores),
                        "incomplete digit scores")
                require([scores[answer(case, n)] for n in range(3)] == row["logp"],
                        "candidate score labels out of order")
                winners = [j for j, v in enumerate(scores) if v == max(scores)]
                counters = groups.setdefault((tag, kind), Counter())
                counters.update(n=1, emitted=int(emitted_ok), label=int(retained),
                                both=int(retained and emitted_ok), ties=int(len(winners) > 1),
                                unique_top=int(winners == [correct]),
                                differs_from_top=int(row["answer"] - 15 not in winners))
            if same:
                pair = ("both" if left["answer"] - 15 == correct else "letter_only") if right["answer"] - 15 == correct else (
                    "digit_only" if left["answer"] - 15 == correct else "neither")
                paired[pair] += 1
    return groups, paired


if __name__ == "__main__":
    interrupted = read("letter_interrupted.json")
    final = read("letter_results.json")
    cases = read("transfer.json")["cases"]
    require(len(interrupted) == 66, "interrupted run coverage")
    partial = Counter()
    for i, (n, row) in enumerate(interrupted):
        require(n == i // 12, "interrupted row order")
        case = letter_case(cases[n])
        ok, recall = validate(case, row, case["rows"][i % 12], strict=True)
        repeated = final[n]["rows"][i % 12]
        partial.update(n=1, both=int(ok and recall), count=row["completion"],
                       answers_reproduced=int(row["answer"] == repeated["answer"]),
                       recalls_reproduced=int(row["recall"] == repeated["recall"]))
    print("Interrupted, excluded from full comparison", dict(partial))
    groups, paired = pair_comparison(read("numeric_repeat.json"), read("letter_results.json"),
                                     read("transfer_results.json"))
    print(dict(paired))
    for key, values in sorted(groups.items()):
        print(*key, dict(values))
    for tag in ("digits", "letters"):
        print(tag, dict(sum((v for (t, _), v in groups.items() if t == tag), Counter())))

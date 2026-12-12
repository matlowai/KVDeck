# Interpreting the functional smoke test

**KVDeck solved all five problems once the judge extracted Python from three Markdown code boxes.** All 621 hidden checks passed on a single attempt per question. The separate official release passed four problems and failed seven checks on the fifth. The custom text arm passed three problems under the original judge. A judge compatibility issue accounts for one of its two failures.

Read [the three scoring rules and results](RESULTS.md), [exact questions](questions.py), [independent case generator](cases.py) and [aggregate scores](scores.json). All three arms used the same five contracts. The release and custom text request digests matched exactly. The mounted arm passed the body through a primed KV block. The builds, adapter state and context layout are different, so this experiment cannot assign causality to a single change.

## What went wrong

- **Stock text.** The jobs function chose the lexicographically greatest sequence on an otherwise exact tie. The contract requires the smallest. In a two-job example, both jobs occupy [1, 3), cost one and earn two, with a total budget of two. The correct result is [0]. The release answer returned [1]. Rechecking unchanged code against the reverse tie convention explained all seven misses. None of those misses was a parsing failure.
- **Custom text.** The simultaneous-edit answer was invalid Python. The journey answer used a legitimate Python list item accessor as a sort key, which the original sandbox rejected before running it. The zero for that cell means no tests were credited. A separate diagnostic permitted that form specifically for sort keys on a list comprehension. The exact same journey answer then passed 125/125. Applying the supplemental judge to every answer changed no other score. Custom text therefore reached 4/5 problems and 496/621 checks under that diagnostic. Keep the primary scores intact.
- **Mounted.** Three answers were enclosed in a single code fence. The frozen judge allows this for behavior. Only two replies were valid Python without removing Markdown. A tool requiring strictly bare code would need a separate formatting check.

## Reproduction and next test

The five contracts cover integer allocation, simultaneous Unicode edits, dependency scheduling, time-dependent routes and budgeted interval selection. The case generator uses seed 612121. Running the following in this directory checks the fixture counts without writing any files.

```bash
python3 -B -c "from cases import build; print({k: len(v) for k,v in build().items()})"
```

Expected counts in task order are 124, 125, 123, 125 and 124. All five independent reference implementations passed. One deliberately broken variant per question failed. Original model responses and private execution traces are not published. The errors in the table are correlated within each problem, so 621 checks are not 621 independent problems. The two calls with accounting discrepancies reached the reasoning budget. Their outputs were graded, but the comparison makes no cost claim.

The result is encouraging for basic coding coherence. It does not demonstrate general coding superiority or release readiness. Freeze a harder held-out set, retain negative controls for equal ties, and compare ordinary text and mounted context at fixed adapter state. Report whether the answer works as delivered and whether it works after removing a single code box. See the [50-problem proposal](NEXT.md).

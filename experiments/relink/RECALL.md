# Can a model score a label correctly and still emit its neighbor?

December 12, 2026 · H9e and marker reversal study · [previous H9 results](CONTINUITY.md) · [research decisions and sources](../../docs/lab_notes/REVISION_RESEARCH_2026-12-12.md)

**Yes, on this constrained task.** We held the visible calculation fixed and varied the predicted random draw at the recall decision. Within each of 48 triples the ten recorded recall scores were identical. The low and high draws gave different symbols in 15 triples. In one case the correct label was 4, and the three outputs were 3, 4 and 5 in order of increasing draw. The direction of a sampled error is weak evidence for a change of belief.

## How we got here

A second review of the earlier H9 records noticed a pattern. We rechecked both server processes against the preserved rows. The stopped pass had seven recall errors among 51 new-task rows. The complete follow-up had 14 among 132. All seven and all fourteen advanced one symbol. In the complete follow-up, nine were 2 → 3, one was 4 → 5, two were 5 → 6 and two were A → B. These related attempts stay separate.

All 14 errors in the full panel occurred among the 60 continuations with the seed chosen to match the arithmetic decision. There were none in 60 uninterrupted or 12 ordinary-pause rows. Those groups also differ in intervention mix. The previous study recorded arithmetic scores only. Here are the reconstructed draws, which motivate a separate test of recall.

| Earlier H9 condition | Arithmetic, index 143 | Recall, index 152 |
|---|---:|---:|
| Uninterrupted | 0.95172 | 0.41753 |
| Ordinary late pause | 0.01359 | 0.16442 |
| Matched arithmetic pause | 0.95172 | 0.80667 |

## New test with independent recall draws

We used the original gap calculation, `abs(-12) - k`, with current parameter 9. For each condition we forced the first answer to either 3 (correct) or 5 (wrong), followed by eight fixed tokens. The label had appeared once at forced position 7. We tested labels 2, 4 and 5 among digits, A among A–J, and A and E among ACEGIKMOQS. Group and arm order were shuffled with a fixed seed. The spaced alphabet changes which alternatives are legal.

Each label and first-answer pair had four paths. Read current source uninterrupted, pause without changing it, reselect the same pages, or replace 7 by 9. We selected three pairs of synthetic request seeds before observing the new scores, matching the predicted Philox word at index 152 between fresh and resumed paths. The 144 fixed-answer rows are 6 marker conditions × 2 forced answers × 4 paths × 3 draws. Another 30 gap rows kept the original arithmetic draw contrast with both choices open. Those rows also included an 8 → 9 change.

| Predicted recall draw | Seed fresh / resumed | Correct marker uniquely highest | Errors | Error direction |
|---|---|---:|---:|---|
| 0.139 | 62515 / 665733 | 43/48 | 1/48 | One backward |
| 0.503 | 127738 / 543114 | 43/48 | 2/48 | Two forward |
| 0.801 | 106038 / 402010 | 43/48 | 15/48 | Fifteen forward |

Of the 15 high-draw errors, the correct marker was uniquely highest in ten, tied for highest in three, and below the maximum in two. Seven occurred after a forced 3 and eight after a forced 5. The 48 fixed-answer spaced-alphabet rows had zero errors. This gives no direct evidence about which successor a spaced-alphabet **error** would select. The 30 free-choice gap rows had six recall errors. The labels, task and draw levels are deliberately selected. These are paired diagnostics, not independent trials or a population error rate.

For the 3, 4, 5 example, the uninterrupted task had label 4 and a forced first answer of 5. After applying the documented sampling approximation in token-ID order, the cumulative intervals for 3, 4 and 5 were approximately 0.105–0.148, 0.148–0.679 and 0.679–0.897. The three predicted draws land in those intervals. This explains the emitted sequence without identifying why the adjacent alternatives carried probability.

## Does assigning an old answer to the label help?

We also rechecked the earlier magnitude case `abs(-30) // k`. For 6 → 9 the old answer is 5 and the new answer is 3. In two earlier processes, changing the single marker ID from 4 to 5 raised the conditional mass on 3 from 5.14% to 95.98% and from 1.07% to 95.73%. The numeric tapes otherwise matched. That prompted a reversal test.

The new panel exchanges the roles of 5 and 6. With old parameter 5 the old answer is 6. With old parameter 6 the old answer is 5. Parameter 8 is an answer-preserving control. All end at 9. We kept the original H9 first-slot matched seeds. The following table shows **raw probability mass on 3 conditional on the ten arithmetic digits**, before sampling filters.

| Previous parameter → 9 | Marker 2 | Marker 5 | Marker 6 | Marker A |
|---|---:|---:|---:|---:|
| 5 → 9 | 94.91% | 93.68% | 94.24% | 97.23% |
| 6 → 9 | 95.82% | 95.73% | 91.91% | 49.80% |
| 8 → 9 | 97.68% | 94.53% | 96.30% | 95.34% |

The 12 changes were repeated with reversed ordering and fresh handles in the same process. All 12 repeated both vectors and both choices exactly. Labeling the old answer beat labeling the old parameter by 0.56 and 3.83 percentage points in the two reversal rows. The disjoint digit 2 did at least as well as either. This is weak directional evidence for a role effect. It does not support a general rescue rule.

**The largest caution comes from marker 2.** On 6 → 9 the earlier processes both assigned 3.21% to the correct answer with this marker. The new panel assigned 95.82%. The initial and final source IDs, prompt, forced tape and separator match. The request sequence, set of extracted blocks, grammar spelling and score instrumentation were not all held fixed across protocols. Test those factors separately before attributing the difference to meaning or serving order. Marker 4 was not in the reversal panel, so this is not a repeat of the original 4-versus-5 contrast.

The magnitude panel had 72 rows. For each marker and order we checked three old references, the fresh target, pause, same-page replacement and three actual changes. Of 24 changed rows, 22 passed arithmetic, 12 passed recall and 10 passed both. Eighteen passed a local screen requiring the corresponding old, fresh, pause and same references correct jointly, plus identical observed pause and same scores and choices. Ten of those 18 passed jointly. This screen lacks H9's extra fresh repeat and independent reader. Never pool those denominators.

## Accounting and verification

| Separate process | Completions | Source extractions | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|
| First attempt, stopped | 161/246 | 18 | 154 | 154 | 0 |
| Follow-up | 246/246 | 50 | 154 | 154 | 0 |

The first attempt stopped when the 161st request reached 398 consumed and 141 generated tokens. The intended point was 397 and 140. We kept the late row and excluded the incomplete set from matched analysis. The reversal panel had not begun. The next process repeated the whole protocol and would retain any missed endpoints while excluding the affected sets. All endpoints matched. The 50 full sets had exact equality of both score vectors and both choices for pause versus same pages. That does not erase the [earlier null failure](CONTINUITY.md).

We used the [same fork](https://github.com/matlowai/hyperflare-inference/commit/4add0cd57f623b10e2dab519798ae63d5c393170), WARMIND Qwen4 35B A3B DUO, adapter scale 0.35, no draft tokens and a 69,632-token allowance. The [continuation key](https://github.com/matlowai/hyperflare-inference/blob/4add0cd57f623b10e2dab519798ae63d5c393170/helios/src/server/runtime.rs#L870-L880), [Philox reference](https://github.com/matlowai/hyperflare-inference/blob/4add0cd57f623b10e2dab519798ae63d5c393170/ignition/components/sampling.py#L239-L258), [core settings](sampling.json), grammar, temperature 0.7 and top-p 0.95 predicted the recall emission on 161/161 and 246/246 rows using observed endpoints. Arithmetic predictions matched 30/30 and 102/102 open decisions. Device random words and post-filter probabilities remain unobserved. Multiple draws can produce the same output.

Run these offline checks from the repository root.

```sh
python3 -IB experiments/relink/score_recall.py
python3 -IB -m unittest discover -s experiments/relink -p 'test_*.py'
```

[Reduced synthetic rows](recall.json) · [scorer](score_recall.py) · [tests](test_recall.py). The fields array defines the row order. Scores follow digit or declared alphabet order. Level −1 means the free first decision. In the gap task, change0 and change1 start at 8 and 7. In magnitude, indices 0, 1 and 2 start at 5, 6 and 8. The tables exclude operator logs, prompts and service metadata. These data support offline scoring only.

The next discriminator is a matched sequence of prior requests with a fixed payload, followed by a balanced marker and alphabet permutation. [Research rationale and prior work](../../docs/lab_notes/REVISION_RESEARCH_2026-12-12.md).

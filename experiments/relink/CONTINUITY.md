# Does a pause change the answer?

December 12, 2026 · H9 sampling study · [earlier transfer screen](TRANSFER.md) · [lab notebook](../../docs/lab_notes/RELINKING_2026-12-12.md) · [revision plan](../memory_research/direct_edits/PLAN.md)

**Matching one sampling draw reduced disagreements with uninterrupted generation from four to one in twelve comparisons. All three conditions got eight calculations right.** The model sometimes became more consistent about a wrong answer. Separately, a change in prior source could reverse the highest-scoring digit under a matched draw.

These are aggregate results from local, constrained Qwen4 probes. The [public replication package](README.md) covers the earlier pilot and H7. The H9 launchers, raw receipts and F1 filesystem harness are outside this package. The tables below allow a check of the arithmetic and denominators. They do not provide a device trace.

## The question raised by H7

In the [letter follow-up](TRANSFER.md), the correct digit ranked first in all twelve late unchanged controls, but only four emitted it. In both full-score panels we normalized the first open position's ten digit log probabilities using the sum of their exponentials. Total variation (TV) is half the sum of the absolute differences between corresponding normalized probabilities. A zero here applies only to those ten values.

| H7 panel | Median TV, fresh vs pause | Median TV, two histories ending at the same source |
|---|---:|---:|
| Numeric, early | 0.0635 | 0.3523 |
| Numeric, late | 0.0728 | 0.2716 |
| Letter, early | 0.0324 | 0.0368 |
| Letter, late | 0.0252 | 0.0484 |

Each median covers six related groups. All 24 pause versus identical-page comparisons matched exactly. So did the 12 distinct fresh versus separately extracted target pairs. The letter intervention also changed the recall alphabet. One earlier parameter edit shifted internal token positions despite holding total length fixed. The next matrix controlled that shift.

## How H9 separated the draw from the scores

The [request parser](https://github.com/matlowai/hyperflare-inference/blob/4add0cd57f623b10e2dab519798ae63d5c393170/helios/src/server/request.rs#L1106-L1184) and [captured core settings](sampling.json) imply a temperature floor of 0.7 and fixed top-k of 20. Requesting zero did not give greedy decoding. The [worker](https://github.com/matlowai/hyperflare-inference/blob/4add0cd57f623b10e2dab519798ae63d5c393170/helios/src/server/runtime/kvlink.rs#L3662-L3664) derives a continuation seed, and the [sampler](https://github.com/matlowai/hyperflare-inference/blob/4add0cd57f623b10e2dab519798ae63d5c393170/ignition/components/sampling.py) resets its counter on admission.

We searched for pairs of synthetic request seeds that give the same predicted Philox word at the arithmetic choice. We selected pairs with a large difference from the ordinary interrupted draw before examining the new scores. These extreme draws are a stress test. The first 143 output IDs were forced. The calculation occupies index 143, then eight fixed tokens lead to the recall choice at index 152.

| Generated at pause | Consumed cursor | Fresh and ordinary seed | Matched pause seed | Predicted common word | Predicted ordinary word |
|---:|---:|---:|---:|---:|---:|
| 33 | 290 | 34813 | 369068 | 3267853330 | 114759191 |
| 140 | 397 | 165987 | 431257 | 4087593121 | 58368077 |

For example, the late comparison matches counter 143 with counter 3 under a different key. Using the ten raw scores, digit grammar, neutral penalties, temperature 0.7, top-p 0.95 and token-ID order predicted the first digit on 144/144 historical H7 observations, then 91/91 and 192/192 H9 requests in separate server processes. This is a check against observed choices. Multiple draws can select the same token. The actual device counter, draw and post-filter probabilities were unobserved. The later recall draw was uncontrolled and followed the sampled arithmetic answer.

In each process the original section/A calibration ran five times at each timing. Uninterrupted, matched pause and identical reselection each emitted the correct 3 on 5/5 at each timing. Ordinary pause emitted 2 on 5/5. Both pause conditions had identical digit scores and the same raw winner, 3.

## The full follow-up

Each of three calculations had four supplied labels. Marker 2 was disjoint from the parameter and answer sets, 4 was an old parameter, 5 was an old answer, and A used letter recall. Each edit changed one token in a 256-token source. The unrelated edit changed a comment in that same block. There was no separate unrelated file in this test.

| Twelve paired groups | Equal score vectors | Different emitted digits | Median TV |
|---|---:|---:|---:|
| Fresh vs immediate repeat | 12 | 0 | 0 |
| Fresh vs separately extracted target | 11 | 0 | 0 |
| Fresh vs ordinary pause | 0 | 4 | 0.0176 |
| Fresh vs matched pause | 0 | 1 | 0.0176 |
| Ordinary pause vs matched pause | 12 | 4 | 0 |
| Matched pause vs identical pages | 12 | 0 | 0 |
| Matched pause vs unrelated comment | 0 | 0 | 0.0360 |
| Two old parameters, same target | 0 | 4 | 0.1574 |

**The two kinds of failures separate by task.** Each task has four two-history comparisons and eight real changes. The following breakdown is post hoc. The four markers on one calculation are related observations.

| Calculation | Median TV between histories | Both answers correct, all changes | Changes passing controls | Arithmetic correct among qualified | Marker correct among qualified | Both among qualified |
|---|---:|---:|---:|---:|---:|---:|
| Magnitude, `abs(-30) // k` | 0.7011 | 3/8 | 6 | 4/6 | 4/6 | 2/6 |
| Padding, `17 % k` | 0.2263 | 0/8 | 0 | — | — | — |
| Gap, `12 - k` | 0.0148 | 4/8 | 6 | 6/6 | 3/6 | 3/6 |
| Total | 0.1574 | 7/24 | 12 | 10/12 | 7/12 | 5/12 |

A qualified change needs both choices correct on the corresponding old reference, current target, repeat, independent warm reader, matched pause and identical reselection. The two unchanged score vectors must match exactly. Adding the unrelated comment control leaves the same 12 in this pass. Across all 24 changes, arithmetic passed 13 times and recall 17 times. Of the 12 qualified changes, five passed both, five passed arithmetic alone and two passed recall alone. No case failed both. These counts describe the supplied label, with no evidence yet for preserving a self-derived decision.

**A case to reproduce.** With marker 4, change either 4 or 6 to 9 in the magnitude task. The new answer is 3. Both histories passed every control including the comment change. The 4 → 9 history produced 3, while 6 → 9 produced its old answer 5. The raw winner also changed. Both retained the marker. The conditional mass on 3 was 93.87% versus 5.14% on the first pass and 96.89% versus 1.07% on the follow-up. This identifies a repeatable behavioral contrast. It does not localize a layer or prove a cause. The marker overlaps one old parameter.

## A failed control and the accounting

The first pass stopped after 91 of 172 planned requests. On padding with marker 2, matched pause and identical reselection had TV 0.21586 and both emitted the incorrect 9. Eight real changes had run, three passed jointly and two of six qualified changes passed. Keep that stopped run separate.

The follow-up retained the calibration gate and would omit changes within a group that failed score equality. All 12 groups cleared it. The same padding control matched in five further repeats, but all 20 targeted observations were wrong. The correct target was 8. Across the 91 rows common to both runs, all 91 first choices, 90 labels and only 61 score vectors repeated exactly. The cause of the intermittent discrepancy is open.

| Sequential lane | Completion requests | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|
| Contiguous source, existing worker | 48 | 154 | 154 | 0 |
| Isolated fork, stopped first pass | 91 | 154 | 154 | 0 |
| Isolated fork, follow-up | 192 | 154 | 154 | 0 |

The independent contiguous lane got 34 calculations and 41 labels right, 27 jointly. Its draft setting was seven tokens. The isolated worker used zero draft tokens. Both used WARMIND Qwen4 35B A3B DUO, adapter scale 0.35 and a 69,632-token allowance. The 192 requests include 40 calibration calls, 132 task rows and 20 targeted retests. The first and second fork runs also used 26 and 82 extractions respectively. These different runtimes cannot support a speed comparison or a pooled success rate.

**Next test.** Hold the arithmetic answer fixed, match a new draw at recall and repeat with several preselected draw levels. Pair the magnitude failure with the gap control, track the padding discrepancy independently, and compare live retention with fresh replay. Only then test whether an independently earned choice survives a revision.

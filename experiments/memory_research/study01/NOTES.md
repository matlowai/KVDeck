# Study 01 · Splitting stable context

## Evidence

Does splitting reduce mounted rebuild work while preserving cross-file
generator order? **The joint prediction failed.** Both split mounted answers
on the original revision failed exact scoring. The changed mounted answer
passed. Scoring only the edit would hide both failures.

The controller measured one greedy seed per layout, with a 65,536 output
allowance. Each sequence ran mounted twice then text twice on the original,
then text and mounted once each on the change. These are dependent calls.
The historical packed control and split run matched on model, both ordered
revision digests and all three text payload digests. The probe uses a common
question and sampling settings. The intended change was packing alone.

| Layout | Exact text | Exact mounted | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|
| Packed | 3/3 | 3/3 | 65.83 | 119 | 0 |
| Split | 3/3 | 1/3 | 94.33 | 138 | 0 |

Generation statistics above cover six answers per sequence. Totals below
include all builds on the mounted side. Wall is summed request time in
milliseconds, excluding release.

| Layout | Fresh text | Fresh mounted | Generated text | Generated mounted | Wall text | Wall mounted |
|---|---:|---:|---:|---:|---:|---:|
| Packed | 966 | 974 | 185 | 213 | 446.21 | 521.56 |
| Split | 0 | 783 | 185 | 385 | 374.07 | 929.57 |

The strongest evidence for splitting is the changed extraction dropping
from 449 to 257 fresh positions. One stable build cost 193, making initial
construction 450 versus 449. Both anchors cost zero fresh and mounted chats
cost 76 per sequence. Thus 192 saved on change minus one extra upfront
explains all 191 saved overall. Both strict bounds passed. Both runs had
balanced counters and verified owned handle release. Any rebuild of stable
material, missed bound or wrong answer defeats the prediction. Split scored
4/6 against the required 6/6.

Text drift was −966. Mounted excess over text grew from 8 to 783, a shift
of 775 despite the smaller build. Shared warm history without reset leaves
starting state uncontrolled. Templates and positions differ across arms.
These direct calls cannot establish equivalent context, a causal packing
effect, speed, or release readiness. Exact misses alone cannot diagnose
stale state or distinguish formatting from reasoning errors. Canonical
prefill, real agent edits, isolation and restart remain untested here.

I applied the offline audit to both controller summaries. It checks schedule,
counts and gates, trusting supplied provenance and lifecycle reports. Missing
or unmatched evidence blocks comparison. No new inference ran. Public
fixtures are synthetic. Run `python3 -B -m unittest discover -v` for six
tests including equality at each bound, a repeated build and missing evidence.

## Teaching exercise

Suppose packed mounted work is 974 and text costs 966. Split builds cost
100 plus twice 300, mounted calls cost 76 and text costs zero. Predict the
change in mounted excess if every answer passes.

Run `python3 -B -m unittest test_study01.Audit.test_drift -v`.
Split costs 776, saving 198 mounted positions. Text saves 966, so the gap
widens by 768. A build saving alone cannot establish an advantage over text.

## Next study

Do both original mounted misses persist when text goes first? After study
verification and controller admission, reverse arm order only for split
packing. Run text twice then mounted twice on the original, mounted then
text on the change. Hold both revisions, question, model, greedy seed,
allowance and warm policy fixed. Use split mounted-first as primary control
and packed mounted-first as historical quality and cost reference.

Predict both original mounted calls recover and all six answers are exact.
Either original miss falsifies full recovery. Any miss fails quality.
Require matched inputs, balanced counters, one stable build, zero cutoffs
and verified release. Report exact by arm and revision, fresh including
builds, generation and wall separately. Retain the 449 and 974 strict
mounted bounds as separate cost checks. Missing evidence blocks scoring.
Shared history and absent packed reverse order prevent causal attribution.
No release credit.

GPU split sequence CD

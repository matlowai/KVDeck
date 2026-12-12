# Study 03 · Do equal repair counts imply paired agreement?

## Evidence

The controller deferred the repeat request. The earlier deferral recorded
insufficient headroom. Both order slots have been requested. There are
zero of six reverse calls to score. Mounted-first split missed both original
mounted answers and retained the changed answer. Packed passed all six.
Neither recovery nor unchanged usage can be inferred. Either original miss
would refute recovery and any mounted chat count change would refute usage
equality independently. All prior quality, cost and receipt gates remain
open for reversal. No new inference ran.

The independent closed pilot paired selected text with mounted context on
one issue across four seeds. No other closed pairs were available. Each
arm applied and parsed one edit in four and matched zero reference trees.
**At least two and at most three of four pairs failed strict application
in both arms.** Thus a failure confined to one representation cannot
explain all misses. The strongest contrary possibility for paired parity
is that different seeds succeeded, giving one loss in each direction.
Common parseable pairs range from zero to one. Common reference matches
are exactly zero. These are sharp bounds from marginal counts, obtained
by placing successes on disjoint or overlapping seeds. No seed assignments
were observed. Tests enumerate all binary pairs through five seeds.

| Arm | Fresh including setup | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|
| Text | 25408 | 33598.75 | 56639 | 0 |
| Mounted | 9529 | 35320.25 | 61654 | 0 |

Mounted includes 5429 extraction positions. Lower aggregate fresh cost
does not establish savings on paired successes. Known changed paths,
shared cache, text first, differing templates, padding and positions
limit attribution. Repeated seeds do not provide independent issues.

I tested a synthetic single-edit diagnostic that removes one outer JSON
fence while retaining the raw score. A wrapped exact edit recovered a
reference match. Stale revision, absent literal, overlapping matches,
malformed envelopes, unchanged text, broken syntax and a parseable wrong
edit all failed to earn that match. Any such false match falsifies the
diagnostic on these controls. Revision labels are caller attestations.
This toy grammar does not replicate the live parser. No live failure
cause, functional outcome, latency benefit or release readiness is known.

Six tests passed with `python3 -B -m unittest discover -v`.

## Teaching exercise

Suppose a search needs two adjacent copies of a letter and the source
has three in a row. Predict whether removing a wrapper allows the edit.
Run `python3 -B -m unittest test_study03.Repair.test_grounding -v`.
The first and last matches start one character apart. Counting only
nonoverlapping occurrences would report one and silently choose a target.
The diagnostic rejects the ambiguity.

## Next study

How many strict rejections survive removal of an outer formatting wrapper
because the requested source is missing from the selection? Proposed,
blocked on independently verified aggregate instrumentation in the repair
lane. Freeze strict scores and compare raw parsing with wrapper removal
on the same closed calls. For uniquely decoded searches, count exact
occurrences in selected windows and the full pinned source separately.
Report paired counts by issue and seed, including undecodable, ambiguous,
stale and missing cases. Predict at least one strict rejection with zero
selected hits and exactly one full-source hit. Zero such cases with complete
coverage falsifies that prediction. Require reconciled denominators,
unchanged strict scores and zero false recoveries on stale, duplicate and
malformed controls. Missing evidence blocks scoring. Keep reference trees
and blind functional checks separate.

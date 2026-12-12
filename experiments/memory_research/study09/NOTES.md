# Study 09 · When should a parsed edit be reconsidered?

## Evidence

Can a mounted-first policy recover every available reference tree by
consulting text only when mounted parsing fails? **No. It necessarily
misses one to three matches.** This is a bound on selection among
existing outputs. No retries were run.

The closed nonpilot report covers 121 pairs across 79 issues at one
seed. The paired counts reconcile with the cumulative receipt.

| Observed outcome | Both | Text only | Mounted only | Neither |
|---|---:|---:|---:|---:|
| Strict parse | 69 | 2 | 42 | 8 |
| Reference tree | 11 | 3 | 8 | 99 |

Mounted alone matches 19 trees. Three more pairs match only in text,
but only two pairs lack a mounted parse while having a text parse.
Even assigning both to text matches leaves at least one lost match
among the 69 shared parses. Enumerating all compatible allocations
gives 19–21 matches for mounted first versus 14–22 for text first.
Either policy selects 113 parses. The comparator with perfect knowledge
of reference agreement gets 22 matches. Reaching 22 would falsify the
mounted-first bound and require checking the margins or policy.

The strongest counterpoint is that mounted alone beats text by five
matches and text first could lose eight mounted matches. Reversal
offers no guarantee. A different tree could still solve the issue.
Known paths, differing rendering, shared cache, repeated issues,
69 excluded returns and 22 flagged intervals limit interpretation.

| Arm | MeanGen | MaxGen | Cutoffs | Fresh including setup |
|---|---:|---:|---:|---:|
| Text | 13288.74 | 65499 | 0 | 808016 |
| Mounted | 10630.60 | 49150 | 0 | 805284 |

Mounted includes 756601 setup positions. Conditional retry costs and
per-reader setup are unknown. No behavioral, runtime or release gate
cleared.

### Prior recovery proposal

The separate 75-pair header replay still lacks an independent opening
breakdown and neutral swap. The optional REPLAY_LEDGER checker requires
aggregate attestations and reconciles both arms against study08.
Baseline columns are calls, strict parses and trees, header insertions,
post-header parses and trees, and later failures. Each opening class
reports calls, rescues, rescued tree matches and neutral rescues.
Leading double means exactly two adjacent initial openings. Only one
matching boundary line may be removed. The scorer must independently
verify frozen inputs, one complete block, unique visible current source
and unchanged scores elsewhere. Counts cannot prove those attestations.

Across 13 marker failures, fewer than six net rescues falsifies
sufficiency even granting eight text envelopes. Feasibility needs net
plus observed text envelopes at least 14 and zero neutral rescues.
Actual closure requires a measured tie or better. Marker removal alone
cannot supply 14. The combined intervention remains unmeasured.
Synthetic controls exercise these rules without scoring private answers.

Run `python3 -B study09.py` and `python3 -B -m unittest discover -v`.
Five tests passed, including all 729 synthetic three-pair assignments.

## Teaching exercise

Both edits parse on one pair. Only text matches. Predict how many
matches a mounted-first parse fallback loses. Run
`python3 -B -m unittest test_study09.Recovery.test_conflict -v`.
It loses one because a successful mounted parse suppresses reconsideration.

## Next study

Can a cheap edit-size rule recover the missed trees without losing
mounted matches? Proposal only, blocked on independently verified
aggregate comparisons for the frozen 121 pairs. On the 69 shared
parses choose text only when it changes fewer source lines, counting
additions plus deletions under one frozen diff algorithm. Keep mounted
on ties and use the sole parse elsewhere. Compare against mounted-first
fallback on identical candidates. Require all pairs accounted for,
unchanged sole selections, at least one new tree match and zero lost
matches. Any loss or no gain falsifies the rule. Report switches and
paired gains and losses separately. Missing evidence leaves it open.
Require held-out replication and independent blind tests before any
claim about repair quality.

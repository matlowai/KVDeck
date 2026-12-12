# Study 24 · Missing commits during restart

## Evidence

Can complete revision coverage expose a lost reversal while accepting intact
neighbor writes? Yes in this CPU simulation with a trusted snapshot revision.

Study 22 supplied uninterrupted decisions and commit transitions. We recorded
both values before and after each revision and verified that projecting target
changes reproduced the study 23 journal. Study 23 supplied restart images with
the counter reset to eight, a no-op on NN. N increments the neighbor, T doubles
the target and R restores its arrival value. Each history ran intact and with
revision nine, ten or both deleted before projection. These are 16 paired
fixtures and 32 recovery attempts. A deleted neighbor leaves no gap visible
to the target-only control.

Both policies matched all four intact decisions. Only NN authorized the edit.
The full journal required consecutive revisions from one through the snapshot,
linked transitions and matching endpoints before counting target changes.

| Missing commits | Target only | All revisions |
|---|---|---|
| NN, any loss | 3 correct applies | 3 blocked |
| TR, either single | 2 blocked | 2 blocked |
| TR, both | 1 stale apply | 1 blocked |
| NT or TN, neighbor alone | 2 correct conflicts | 2 blocked |
| NT or TN, target lost | 4 blocked | 4 blocked |

All 12 incomplete full journals stopped before drain. This stranded 3/3 valid
conditional edits and withheld nine conflict decisions. All twelve following
writes also waited. Reject any missed stop, intact mismatch, stale effect,
duplicate mutation, counter error, reader divergence or neighbor loss in the
full arm. Require the stale paired-loss control. Drained cases checked both
writes against canonical state and exercised retained and retired retries.

The strongest counterexample was one extra TR trial. With both records gone
and the snapshot revision also reset to eight, full recovery admitted a stale
edit. The restored value and journal endpoint agreed. Revision coverage alone
cannot establish freshness. Serialized fixtures leave disk durability,
concurrency, actual KV state and live recovery untested.

Separately, the observed closed repair receipt covered 254 pairs across 93
issues and two seeds. Text and mounted arms parsed 127 and 222 strict edits
but matched 26 and 44 reference trees. Fresh positions including setup were
1824254 and 1817817. MeanGen / MaxGen / Cutoffs were 14311.18 / 65499 / 0
and 12269.24 / 58347 / 0. Known paths, excluded incomplete batches, different
rendering, shared cache and different restart task mixes limit comparisons.
These aggregates establish neither functional success nor recovery quality.
No release gate cleared.

Validate with `python3 -B study24.py` and `python3 -B -m unittest discover -v`.
Six tests passed using public siblings without a ledger.

## Teaching exercise

A queued doubling saw 256. Two commits changed it to 512 and back. Both
records vanish but revision ten survives. Predict which policy reaches the
following unconditional doubling and what value it leaves.

Run `python3 -B -m unittest test_study24.Coverage.test_reversal -v`.

Target-only recovery counts eight changes and permits both doublings, leaving
1024. Full recovery sees eight records for ten revisions and stops at 256.
Uninterrupted execution refuses the first doubling and ends at 512.

## Next study

Can an independently retained committed revision detect a matching rollback
of the snapshot and journal? Proposal only, blocked on a synthetic durable
commit receipt. Compare full coverage alone with a receipt equality check
before drain. Use all four histories with current images and with coherent
prefixes one or two commits behind, including queue and reply state. Keep the
mixed TR fault as a positive control. Require the old arm to admit stale TR,
the new arm to stop every lagging image and all current images to match
uninterrupted decisions, readers and neighbors. Count blocked valid edits.
Separately delay the receipt on current images to measure false stops and
roll it back with the image to expose the independence assumption.

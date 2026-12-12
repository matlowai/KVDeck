# Study 22 · Does a restored target still authorize a queued edit?

## Evidence

Can a queued doubling require uninterrupted target validity while tolerating
neighbor writes? In a serialized CPU simulation, a target generation made 4/4
correct decisions. Value equality and fixed global revision each made 3/4.

Study 21 exposed the restoration failure. We added a counter to its queued
intent and atomic root. Each actual change in target bytes increments it.
A separate same-value write recorded a receipt without advancing either clock.
The writer compares the queued generation at commit and records a conflict
as a consumed sequence with no data change.

We ran four histories once per policy, for 12 deterministic runs. In six
rounds with a four-write window, client one queues writes five and six.
Only five is conditional. Client two increments a neighbor (N), doubles the
target (T) or restores its arrival value (R). The required decision follows
from the intervening events, independently of the stored counter.

| Policy | NN | TR | NT | TN |
|---|---|---|---|---|
| Target generation | Apply | Conflict | Conflict | Conflict |
| Value equality | Apply | Apply | Conflict | Conflict |
| Fixed revision | Conflict | Conflict | Conflict | Conflict |

The candidate applied once on NN and left data and revision intact on 3/3
conflicts. Across policies, 12/12 retained retries returned the same reply
and 24/24 retired retries were refused, once before and once after write six.
No retry changed state. Stable replies also preserved both control errors.

Reject any wrong decision, duplicate effect, changed retry result, counter
drift or mismatch against rebuilt source, token history, dependent reader,
revision and neighbor. Both predicted control errors are required. Injected
duplicate effects, reader corruption and neighbor loss all failed validation.

The strongest counterexample came from suppressing both target increments
on TR. The stale edit applied. The event oracle caught the wrong decision
before checking counter drift. This detector assumes complete publication
of generation updates. Restart, competing writers and real KV reuse remain
untested. No GPU measurement or release gate is credited.

Separately, observed closed repairs covered 223 pairs across 93 issues and
two seeds. Text and mounted strict parses numbered 113 and 196, with 22 and
37 reference tree matches. MeanGen / MaxGen / Cutoffs were 14348.97 / 65499 / 0
and 12289.94 / 58347 / 0. Fresh positions including setup totaled 1402774
and 1397163. Known paths, shared cache, differing rendering and 115 excluded
returns limit inference. These aggregates cannot establish functional repair,
paired decision overlap or the frequency of stale edits.

Validate with `python3 -B study22.py` and `python3 -B -m unittest discover -v`.
Eight tests passed. The synthetic replay needs no external ledger.

## Teaching exercise

Write five captures value 256 at revision and generation 8. The other client
doubles it to 512 and restores 256. Predict the two clocks and whether value
and generation checks agree. Run the following check.

`python3 -B -m unittest test_study22.Replay.test_restoration -v`

Both clocks reach 10. Equality allows another doubling to 512 at revision 11.
Generation 10 differs from the queued 8, so the writer returns a conflict
at revision 10 with value 256.

## Next study

Can recovery detect a rolled-back target counter even when the current
source and reader rebuild perfectly? Proposal only, blocked on a synthetic
restart fixture retaining a separate durable sequence of target changes.
Reopen after each intervening write and before draining the queue. Replace
only the final counter with its arrival value in a faulty snapshot. Compare
trusting the snapshot with reconstructing the counter from committed changes.
Include intact snapshots and neighbor-only traffic. Require the trusting
control to accept the stale restoration and reconstructed decisions to match
all four uninterrupted histories with and without rollback. Reject any lost
neighbor, false refusal, stale effect, duplicate or reader divergence.

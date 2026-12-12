# Study 23 · Recovering a queued edit after counter rollback

## Evidence

Can restart recover target validity when the source and reader are correct but
the saved counter is old? With an intact change journal, reconstruction matched
8/8 uninterrupted decisions. Trusting the snapshot matched 5/8.

We simulated 16 restart sequences on CPU, one per history, snapshot condition
and policy. Each sequence reopened after each of two intervening writes and
again before draining the queue. The snapshot holds source, revision, neighbor,
counter, receipts and queued intents. Reopening rebuilds token history and the
dependent reader. A separate byte stream records revision and both values for
each committed target change, starting from value one. Reconstruction checks
order, continuity and endpoint, then counts changes.

N increments the neighbor, T doubles the target and R restores its arrival
value. The fault sets only the final saved counter to eight. On NN this does
nothing. Study 22 supplied the uninterrupted decisions.

| History | Baseline | Both intact | Trust rollback | Rebuild rollback |
|---|---|---|---|---|
| NN | Apply | Apply | Apply | Apply |
| TR | Conflict | Conflict | Apply | Conflict |
| NT | Conflict | Conflict | Apply | Conflict |
| TN | Conflict | Conflict | Apply | Conflict |

Trust failed on all three actual rollbacks, even when the target still differed
from arrival. The generation policy checks only the counter. Reconstruction
preserved the neighbor and matched canonical data and reader after both queued
writes. Retained retries repeated the reply and retired retries had no effect.

Reject any reconstructed disagreement, false refusal, stale or duplicate effect,
counter drift, lost neighbor or reader divergence. Require stale acceptance on
TR under trusting rollback. Injected retry mutation, neighbor loss and reader
damage each triggered rejection.

The strongest contrary result came from two extra TR probes. Dropping the last
journal entry stopped recovery on endpoint mismatch. Dropping both intervening
entries passed validation and allowed a stale doubling. The journal assumes
complete commits. Serialized bytes simulate persistence. Disk durability,
concurrent writers, actual KV recovery and GPU behavior remain untested.

Separately, observed closed repairs covered 244 pairs across 93 issues and two
seeds. Text and mounted arms had 123 and 217 strict parses, but only 25 and 43
reference tree matches. Fresh positions including extraction were 1804207 and
1798034. MeanGen / MaxGen / Cutoffs were 13956.86 / 65499 / 0 and
11735.54 / 58347 / 0. Known paths, different rendering, shared cache and 119
excluded returns limit inference. Task mixes differed across the restart.
These counts establish neither functional correctness nor rollback frequency.
No release gate cleared.

Validate with `python3 -B study23.py` and `python3 -B -m unittest discover -v`.
Eight tests passed. No external ledger is needed.

## Teaching exercise

A queued doubling saw 256 at generation eight. Another writer changed 256 to
512 and back to 256. The saved counter returns to eight. Predict the target
after the conditional doubling and one unconditional doubling under each policy.

Run `python3 -B -m unittest test_study23.Restart.test_restoration -v`.

Trust allows both writes and ends at 1024. Reconstruction counts two changes,
restores generation ten and refuses the first write. The second ends at 512.

## Next study

Can a journal covering every revision distinguish a missing reversal pair from
legitimate gaps caused by neighbor writes? Proposal only, blocked on a synthetic
journal that also records neighbor commits. Require continuous revision coverage
through the snapshot revision before trusting a reconstructed count. Compare
with the target-only journal on the four histories with intact records and with
each possible single or double deletion among the two intervening writes.
Keep the counter rollback. Require the old control to miss paired loss on TR.
Reject any stale effect, reader divergence or lost neighbor. Require all four
intact decisions to match uninterrupted execution and all twelve incomplete
journals to stop before drain. Report blocked valid edits separately as an
availability cost. This assumes the snapshot revision itself remains correct.

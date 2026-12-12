# Study 28 · An independent event counter

## Evidence

Can a counter detect acknowledged shared rollback while letting interrupted
updates finish? In four synthetic histories of 26 events, the outbox alone
accepted 59/59 stale duplicates after both records rolled back one event at
unchanged revision. The independent counter stopped all 59. All 59 remained
unresolved because neither record retained the missing operation. Both gates
accepted 104/104 intact duplicates and stopped the other 41 adjacent losses
where the revision changed. With a current slot, 59/59 server-only losses
at unchanged revision still repaired exactly.

The caller retries with the same history and event number. First persist the
client slot containing the planned result. Then persist the server snapshot,
log and receipt together. Advance the existing revision receipt on a commit,
then advance the independent event counter before returning the reply.
Readers wait for agreement. A retry can recompute a planned transition from
its predecessor or finish publication from the matching server and slot.

We interrupted immediately before and after each of 357 atomic writes
(104 slots, 104 servers, 45 revisions and 104 counters). Adjacent boundaries
can have identical durable state. All 714/714 retries matched uninterrupted
execution, including replies, retirement, queue order and remaining readers.
Of 714 counter writes across those runs, 610 occurred on retry and 104 before
interruption. A further duplicate wrote nothing. Any acknowledged loss
admitted, intact stop, premature reply, repeated durable effect, blocked
pending retry or reader difference rejects the intervention in this model.

**Strongest contrary evidence.** In a separate substitution control, we paired
each cut with every different server cut from another history at the same
event count and revision. Swapping both records admitted 96/96 wrong states.
A count establishes progress but cannot identify which history made it.
Rolling back the counter too also defeats detection in the queue example.

These are dependent simulations with one writer, deterministic transitions,
ordered atomic storage and a trusted counter outside the rollback domain.
We did not test torn writes, concurrent readers, real restarts or latency.

Separately, the closed live diagnostic observed 298 balanced pairs across
94 issues and two seeds. Text and mounted arms respectively produced 145 and
254 strict parses but only 29 and 51 reference tree matches. Fresh positions
including setup were 1,905,354 and 1,897,869. MeanGen / MaxGen / Cutoffs were
14,943.35 / 65,499 / 0 and 13,090.25 / 65,230 / 0. Known paths, excluded
calls, shared cache, rendering differences and changing restart cohorts limit
inference. Functional correctness and live recovery remain unverified.
No release gate is cleared.

Run `python3 -B study28.py` and `python3 -B -m unittest discover -v`.
Six tests passed.

## Teaching exercise

The queue contains five. The client saves the plan to append six and stops
before the server write. Predict whether a reader can proceed and how many
times six appears after two deliveries.

Run `python3 -B -m unittest test_study28.CounterGate.test_pending_enqueue -v`.

The new slot disagrees with the old server, so the reader waits. The first
retry publishes the queue and advances the counter. The next delivery only
returns the saved reply. The queue contains five then six, once each.

## Next study

Can a digest stored atomically with the independent count reject a different
history at the same position? Proposal only. Bind the count to the server
fingerprint and client slot. Compare with the count alone on the 96 paired
substitutions. Also substitute both records just before counter advancement
to test whether the predecessor digest actually constrains pending retries.
Require zero wrong admissions or premature replies, all 104 intact deliveries,
all 59 shared stops, all 59 server repairs and exact completion on all 714
interrupted runs. Reject any divergence in replies or following readers.
Report added durable bytes, writes and unresolved stops separately.

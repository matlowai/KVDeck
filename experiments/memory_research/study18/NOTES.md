# Study 18 · Recovering the reply after a write

## Evidence

Can a reopened writer distinguish a retry from a second doubling? Study 17 found
26 duplicate effects after lost replies. Here the synthetic root publishes the
request key, parent, action, resulting revision and value with the edit. A matching
request returns its saved reply before the stale parent check. Reusing a key with
a different parent or action fails.

**CPU simulation.** From 26 first-write snapshots we stopped the dependent write
at five phases each, including 26 published but unacknowledged roots. We also
stopped at 244 partial byte and 234 partial history boundaries. These are branches
of one fixture, not independent trials.

In 130/130 main and 478/478 partial branches, two retries left exactly one effect
and returned the original result both times. A fresh request added one effect in
608/608. All 1216 conflicts failed and all 608 late retries returned the first
reply without rolling back the second change. Any wrong reply, missing or extra
effect, accepted conflict or neighbor drift fails the gate. We checked whole
roots against clean rebuilds including histories and the following caller.

For the two immediate retries, fixed parents preserved the right state everywhere
but rejected 182/260 main and 478/956 partial calls without returning the result.
Refreshing the parent produced 182 and 478 extra effects respectively. Fixed
parents and receipts each built 390 and 2390 states on those retries. Refresh
built 1300 and 4780. Receipts improved reply recovery with no state savings over
fixed parents.

| Through late retry | Main | Partial |
|---|---:|---:|
| Source states built | 1690 | 7170 |
| Request opens | 910 | 3346 |
| Receipt comparisons | 1092 | 3824 |
| Receipt bytes added | 5355 | 19703 |
| Receipt bytes decoded | 22425 | 78609 |

Totals charge each branch from the interrupted attempt through both conflicts
and the final retry, including abandoned construction and the distinct edit.
Bytes count compact JSON records once per append and again per lookup scan.
Counts exclude setup, oracle checks, controls, container overhead and physical
storage. Opens validate histories. State counts alone cannot predict latency.

**Strongest contrary result.** Keeping only the newest receipt lost 608/608 late
replies despite preserving the correct value. The intervention assumes intact
records, atomic publication, one writer and stable request keys. It covers positive
settings only. Torn roots, concurrent requests and real persistence remain open.

**Separate observation.** In 195 closed repair pairs across 89 issues at one seed,
104 text and 177 mounted strict applications parsed. Only 21 and 32 matched the
reference tree. MeanGen / MaxGen / Cutoffs were 13780.08 / 65499 / 0 and
12162.96 / 58347 / 0 respectively. Fresh totals including setup were 1335201 and
1330712. Known paths, differing rendering, shared cache and 101 excluded returns
limit inference. These aggregates cannot identify retries or verify behavior.
The historical retry join, runtime parity, GPU cost and release gates remain open.

Validate with `python3 -B study18.py` and `python3 -B -m unittest discover -v`.
Six tests passed.

## Teaching exercise

Start at 1. Lose the reply after publishing 2. A different request then publishes
4. Predict the reply and current setting when the first request returns.
Run `python3 -B -m unittest test_study18.Recovery.test_delayed -v`.

The reply reports revision 1 and value 2. The setting stays at 4. The earlier
receipt describes what that request did. Evict it and the old parent can only
trigger a stale rejection in this implementation.

## Next study

Can explicit client acknowledgements bound receipt storage without losing an
outstanding reply? Proposal only, blocked on modeling acknowledgement order.
Compare full retention and newest-only retention with a per-client contiguous
acknowledgement watermark. Keep replies above the watermark and reject retired
sequence numbers. Interleave two clients, delay one early reply, reorder later
acknowledgements and reopen at each retirement boundary. Measure peak and final
bytes including watermarks, lookup work and exact outstanding replies. Reject on
any lost outstanding reply, duplicate effect, accepted retired request or neighbor
change. Require fewer final bytes than full retention after both clients catch up.
Report peak growth during the delay even if final storage falls.

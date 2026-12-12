# Study 25 · Recovery with an independent commit receipt

## Evidence

Can a separately retained revision detect a coherent rollback that passes
study 24 journal coverage? In this simulation it stopped 8/8 old images.
It also stopped 8/8 current images when the receipt lagged.

We serialized a separate increasing revision after each successful write.
We checked that each prefix reopened with its own receipt. The intervention
requires equality after full coverage validation and before issuing any edit.
Reject any lag admitted, any mismatch with uninterrupted current decisions,
readers, retries or neighbors, or failure to reproduce the stale TR control.

N increments a neighbor, T doubles the target and R restores its arrival value.
Each history supplied three paired images. Revision eight held one queued
intent, nine held two and both retained four replies. To score admitted
prefixes we delivered the two missing early acknowledgements and issued only
the conditional edit. Revision ten had closed the gap and drained both edits
during evaluation. Stale means applying despite an uninterrupted conflict.

| Image | Coverage alone | Independent receipt at ten |
|---|---|---|
| Current, 4 | 1 apply, 3 conflicts | Same, all reader checks passed |
| One behind, 4 | 1 stale, 1 valid apply, 2 conflicts | 4 stops |
| Two behind, 4 | 3 stale, 1 valid apply | 4 stops |
| Mixed TR, 1 extra | Stale, final value 1024 | 1 stop |

Mixed TR kept the later queue and replies with revision and log reset to eight.
Uninterrupted TR ended at 512. Both valid lagged NN edits waited despite
unchanged targets. Applying them on old state would still lose neighbor work.

Rolling the receipt back with each prefix reproduced all eight coverage
decisions including four stale applies. Delaying only the receipt by one or
two commits withheld two valid NN edits and six conflicts on current images.
Even a fresh receipt admitted a current NN image with the earlier queue in
one extra fault test. The following write was missing before drain.

These are deterministic fixtures. Independent persistence is assumed.
Disk ordering, concurrency, physical KV recovery and live readers remain open.
Run `python3 -B study25.py` and `python3 -B -m unittest discover -v`.
Six tests passed without a ledger.

Separately, 262 closed live repair pairs across 93 issues and two seeds
produced 128 text and 228 mounted strict parses. Only 26 and 45 matched
reference trees, with 22 shared matches. Fresh positions including setup
were 1839368 and 1832730. MeanGen / MaxGen / Cutoffs were
14490.35 / 65499 / 0 and 12484.87 / 58347 / 0 respectively.
Known paths, shared cache, rendering differences, excluded calls and different
restart task mixes limit attribution. Functional outcomes and recovery were
unmeasured. No release gate cleared.

## Teaching exercise

TR changed 256 to 512 and back. At revision eight the log ends at 256.
Predict the queued decision with receipts ten and eight.

Run `python3 -B -m unittest test_study25.Recovery.test_reversal -v`.

Ten stops recovery because two commits are missing. Eight agrees with the
old log. The rebuilt counter still matches the queued expectation, so the
edit applies even though the intervening changes revoked its authority.

## Next study

Can a receipt detect queue loss between data commits without rejecting
legitimate acknowledgement changes? Proposal only, blocked on a synthetic
event journal. Bind an independent event number and digest to the ordered
queue and reply state after each enqueue and acknowledgement. Compare with
revision equality alone across all four histories. Restore an earlier queue
or earlier replies separately at equal data revision. Include intact cuts
before and after gap closure. Require the old arm to admit the observed NN
queue loss. Reject any admitted substitution, intact stop, missing following
write, changed retry or reader mismatch after replaying the remaining events.
Count extra receipt updates per data commit.

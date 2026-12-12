# Study 02 · Does text first restore both mounted answers?

## Evidence

**Order comparison blocked.** The designated controller GPU report was absent
at inspection. No current sequence receipt appeared in the live inventory.
There are zero observed candidate calls of six planned. Headroom, execution
status, exactness, counters, cutoffs, release and costs are unknown. Neither
recovery nor persistence has been observed under reversal. No inference ran
here. The earlier text-first split probe used a different question and cannot
fill this cell.

The primary control is split mounted-first. Packed mounted-first supplies
the historical reference. I aligned their two recorded sequences by arm,
revision and repetition. Across three mounted chat pairs, **all three matched
on logical, fresh and reused positions, yet two lost exactness**. Both losses
were on the original. The split calls generated 39 and 71 more tokens there.
The changed pair retained exactness despite generating 61 more tokens.
Thus neither equal usage nor longer generation distinguishes the failures.
Text retained all three answers with identical generation lengths even though
only one pair matched on usage. These are dependent comparisons on one
greedy seed with a 65,536 allowance.

Observed control totals by revision include anchor and stable construction
on the original where applicable, and each source build on its own revision.
Wall sums request milliseconds excluding release. Generation includes builds.

| Layout | Arm | Revision | Exact | Fresh | Generated | Wall ms |
|---|---|---|---:|---:|---:|---:|
| Packed | Text | Original | 2/2 | 483 | 66 | 189.12 |
| Packed | Text | Changed | 1/1 | 483 | 119 | 257.09 |
| Packed | Mounted | Original | 2/2 | 490 | 146 | 352.80 |
| Packed | Mounted | Changed | 1/1 | 484 | 67 | 168.76 |
| Split | Text | Original | 2/2 | 0 | 66 | 153.32 |
| Split | Text | Changed | 1/1 | 0 | 119 | 220.75 |
| Split | Mounted | Original | 0/2 | 491 | 257 | 635.63 |
| Split | Mounted | Changed | 1/1 | 292 | 128 | 293.94 |

Across six chats each, packed MeanGen 65.83, MaxGen 119, Cutoffs 0.
Split MeanGen 94.33, MaxGen 138, Cutoffs 0. Both reported balanced
counters and verified handle release. The strongest counterpoint to
rejecting split outright is the correct changed answer with 257 fresh
build positions versus 449 and total mounted fresh of 783 versus 974.
Neither saving offsets the original failures.

The audit checks text twice then mounted twice, then mounted before text
on change. Either original mounted miss falsifies recovery. Any miss fails
quality. Changed build below 449 and total mounted below 974 are separate
strict tests. Missing provenance, an extra stable build, broken accounting,
cutoffs or unverified release block scoring. The caller must verify matched
inputs and policy independently. The optional ledger reader expects packed,
split and candidate summaries plus verified attestations. An ordinary
historical replay ledger alone is insufficient.

Shared warm history, different templates and positions, and no packed
reverse control preclude causal attribution. Equal counts cannot establish
context equivalence. Canonical prefill, agent edits, isolation and restart
remain open. No release credit.

Seven synthetic tests passed with `python3 -B -m unittest discover -v`.

## Teaching exercise

Suppose both original mounted answers recover but the changed text answer
now fails. Predict whether moving from four to five exact answers clears
the gate. Run `python3 -B -m unittest test_study02.Recovery.test_displaced_error -v`.
Recovery passes, quality fails at 5/6 and the joint prediction fails.
Pairing exposes the new loss that the net gain of one hides.

## Next study

Can reversal restore both original mounted answers without shifting a miss
to another call, and does recovery occur with unchanged mounted chat usage?
First reconcile the absent receipt and check availability. Use an existing
valid result if recovered. Only if unused and admitted, collect split
text-first on the original twice per arm, then mounted-first once per arm
on the change. Match revisions, payloads, question, model, greedy seed,
allowance and warm policy to split mounted-first. Compare each call with
its paired control and retain packed mounted-first as historical reference.

Either original mounted miss falsifies recovery. Any mounted chat difference
in logical, fresh or reused counts falsifies unchanged usage independently.
Require six exact answers, one stable build, balanced counters, zero cutoffs,
verified release and matched receipts. Check changed extraction below 449
and mounted total below 974 separately. Report generation and wall by arm
and revision. Missing evidence blocks scoring. No causal or release claim.

GPU split sequence CD

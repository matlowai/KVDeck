# Study 21 · Which queued edits still apply?

## Evidence

Can a queued doubling still require the target value seen at arrival?
In a serialized CPU simulation, rechecking that value made all four correct
decisions. Study 20 measured reordered replies but had no source condition.

We reused its six-round schedule with a four-write window and contiguous
receipt retirement. The first client queues writes five and six behind a gap.
Only five is conditional. The second client doubles the target (T) or adds
one to a separate neighbor (N) in each remaining round. All three policies
saw each ordered pair once, for 12 runs. The new writer checks the condition
and publishes the edit and reply in one transition. A conflict records a
reply and consumes a sequence without changing data or revision.

| Policy | Valid applications on NN | Stale applications on NT, TN, TT |
|---|---:|---:|
| Refresh parent | 1/1 | 3/3 |
| Fix arrival revision | 0/1 | 0/3 |
| Recheck target | 1/1 | 0/3 |

Rechecking gave explicit conflicts on 3/3 changed targets. All 12 retained
retries reproduced the original decision, including the controls' errors.
All 24 retired retries were refused, once before and once after write six.
No retry changed state. We compared source, token histories, dependent reader,
revision and independent neighbor with a clean rebuild after each write.
Any stale effect, false refusal, wrong reply, drift or duplicate rejects the
candidate. Both controls must fail on their predicted cases. Injected neighbor
loss and duplicate effects were detected.

The strongest counterexample to a broader guarantee came from a separate
boundary test. After 256 became 512 and returned to 256, rechecking applied
the edit while fixed revision refused it. Equality cannot prove uninterrupted
validity. Study 16 already required stale revision refusal after reversion.
This value contract cannot replace that safeguard. Concurrent publication,
physical recovery, runtime parity, GPU effects and release remain unverified.

Separately, observed closed repairs covered 220 pairs over 93 issues at one
seed. Text and mounted strict parses numbered 112 and 194, with 22 and 37
reference tree matches. MeanGen / MaxGen / Cutoffs were 14257.03 / 65499 / 0
and 12285.87 / 58347 / 0. Fresh positions including setup totaled 1380483
and 1375012. Known paths, shared cache, different rendering and 110 excluded
returns limit inference. These totals establish neither functional repair
nor stale edits. They cannot measure conditional retry costs.

Validate with `python3 -B study21.py` and `python3 -B -m unittest discover -v`.
Seven tests passed. No external ledger is needed.

## Teaching exercise

Eight doublings from one give 256 at revision 8. Two neighbor increments
advance the revision to 10. Predict which policies return 512 for write five.
Run `python3 -B -m unittest test_study21.Drain.test_neighbor_only -v` and
`python3 -B study21.py`. Refresh and recheck both return 512 at revision 11.
Fixed revision refuses because the shared revision advanced even though the
target stayed at 256.

## Next study

Can a target generation detect a change followed by restoration without
rejecting unrelated writes? Proposal only, blocked on adding a generation
to the queued intent and atomic root. Increment it only on actual target
changes. Replay neighbor twice, target then restore, neighbor then target,
and target then neighbor. Compare value equality and fixed global revision.
Require one application only for the neighbor pair and explicit conflicts
with zero data effects for all three target histories. Retry before and
after retirement. Reject any duplicate, lost neighbor, reader mismatch or
wrong decision. Require equality to miss restoration and global revision
to refuse the neighbor pair. Inject a missing generation update on both
target transitions and require the restoration check to catch it.

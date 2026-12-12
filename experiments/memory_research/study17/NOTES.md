# Study 17 · The write after an interruption

## Evidence

Can a reopened caller safely double the committed setting after publication stops?
Study 16 supplied prefix replay and a clean rebuild oracle. Its revert test left crash
recovery open. This study adds a synthetic single-writer store. Immutable slots
survive reopening. A single atomic pointer selects the visible slot. The reader checks
every history against the source, the caller against the history and the independent
neighbor against its original value.

**CPU simulation.** We branched from each step of the sequence 1 → 12 → 32 → 3 → 3 → 1
→ 01. Each real edit has five cuts, after staging bytes, histories, caller, root
publication and acknowledgement. The no-op only acknowledges. Each branch writes the
caller's answer into the setting. The uninterrupted first edits supply the next
starting points.

All 26/26 branches recovered the expected revision and produced the exact dependent
write. All 130/130 second publication snapshots matched the expected old or new
rebuild, including the neighbor. All 26 stale retries failed. We reject on any
mismatch, lost acknowledged write, accepted stale parent or missed mixed control.
Combining new bytes with previous histories and caller failed validation on 5/5
changes. Answer comparison alone missed 1/5 because 01 and 1 both yield 2.

In a separate sweep we stopped after every nonempty proper prefix of staged bytes (48
cuts) or source states (45 cuts). All 93 retained the prior root and produced the
correct dependent edit. Forcing the pointer onto the incomplete slot failed closed in
93/93 cases. The candidate is computed before staging, so these cuts discarded 465
constructed states and the dependent writes built another 465.

Across the original 26 branches, staging constructed 125 source states including 75
abandoned before commit. Second edits constructed 130 more. Full reconstruction would
construct 510 for the same 51 changing attempts. This excludes common setup, oracle
checks and retry controls. Reopening constructs no source states but scans full
histories. Both approaches refresh callers. Counts imply no latency saving.

**Strongest contrary result.** When the second root survived but its acknowledgement
was lost, rereading the latest parent and retrying the same intent caused 26/26
duplicate effects. A revision check protects a fixed parent. It cannot recognize a
repeated intent submitted against a fresh parent.

**Observed separately.** Across 195 closed pairs on 89 issues at one seed, text and
mounted strict applications parsed on 104 and 177 calls but matched reference syntax
trees on only 21 and 32. Both matched on 17, text alone on 4, mounted alone on 15 and
neither on 159. MeanGen / MaxGen / Cutoffs were 13780.08 / 65499 / 0 and 12162.96 /
58347 / 0. Fresh totals were 1335201 and 1330712 including mounted setup. Known paths,
shared cache, differing rendering and 101 excluded returns limit interpretation. These
structural failures establish neither stale memory nor functional outcomes. The
earlier independent retry join remains open.

Cuts model ordered staging into immutable snapshots in memory. Atomic root persistence
is assumed. Torn root writes, real storage ordering, concurrent writers, backend
equivalence, GPU costs and release criteria remain untested. The oracle shares
tokenization with replay.

Validate with `python3 -B study17.py` and `python3 -B -m unittest discover -v`. Nine
tests passed.

## Teaching exercise

Start at 1. Publish the doubled value but lose the reply. Predict the result if the
caller retries with the original parent, then with the latest parent. Run
`python3 -B -m unittest test_study17.Recovery.test_retry -v`.
The original parent is stale and
leaves 2 intact. The latest parent permits another doubling to 4 because the store
sees a valid new edit.

## Next study

Can a durable operation receipt distinguish a lost reply from a deliberate second
doubling? Proposal only, blocked on adding receipts to the synthetic root. Commit the
original intent, parent and result with the edit. At every second-write cut replay the
same request twice, then submit a distinct doubling and try conflicting reuse of the
original receipt. Compare with fixed-parent rejection and blind refresh. Require one
effect and the same returned result for every repeated request, exactly one additional
effect for the distinct request and rejection of every conflict without neighbor
change. Any duplicate, missing effect, wrong reply or accepted conflict falsifies the
intervention. Count receipt bytes and replay work through the last retry.

# Study 26 · Recovery between commits

## Evidence

Can recovery detect a lost queued edit or restored replies while accepting
legitimate acknowledgements? In simulation the event receipt stopped all
118 substitutions and admitted all 104 intact cuts.

Study 25 supplied the revision gate and the missing-write control. We added
a synthetic journal with 26 events per history. N increments a neighbor,
T doubles the target and R restores its arrival value. NN, NT, TN and TR
each include two enqueues, delayed acknowledgements and a two-edit drain.
Each event seals its number, data revision, ordered queue and reply state
including retirement marks with SHA-256. An independent copy is assumed.
Both arms require commit coverage and a matching independent revision.

We substituted each distinct earlier field value at the same revision once
per cut, holding the event number fixed. Counts are admissions.

| Synthetic input | Revision only | With event receipt |
|---|---:|---:|
| Intact | 104/104 | 104/104 |
| Earlier queue | 14/14 | 0/14 |
| Earlier reply state | 104/104 | 0/104 |
| Extra NN queue from revision eight at ten | 1/1 | 0/1 |

The extra control lost write six under revision equality. Any failure to
reproduce that loss, admitted substitution, intact stop, changed retry,
missing following write or reader mismatch falsifies the intervention.
Both arms replayed each intact suffix against uninterrupted states and
replies. The prior reader checks also verified the conditional decision
and following edit. Only NN applied the conditional. All four applied the
following write. These are dependent fixtures, not failure probabilities.

The cost was 104 receipt updates for 45 commits, counting a combined update
on each commit. The 59 extra updates (1.31 per commit) cover 48 acknowledgements,
eight enqueues and three conflicts. Retry checks are read-only. No timing or
physical persistence was measured.

The strongest limitation appeared at all 59 adjacent equal-revision boundaries.
A receipt one event behind stopped 59/59 current images. Rolling the image and
receipt back together admitted 59/59 old states. The digest cannot prove freshness
after joint loss. Concurrent writers and real storage ordering remain untested.

Separately, 275 closed live repair pairs across 93 issues and two seeds yielded
132 text and 238 mounted strict parses but only 26 and 47 reference tree matches.
Fresh positions including setup were 1862370 and 1855393 respectively.
MeanGen / MaxGen / Cutoffs were 14595.53 / 65499 / 0 and 12485.18 / 58347 / 0.
Known paths, shared cache, rendering differences, exclusions and differing
restart mixes limit attribution. No functional or live recovery result follows.
Release remains blocked.

Run `python3 -B study26.py` and `python3 -B -m unittest discover -v`.
Six tests passed using public synthetic fixtures.

## Teaching exercise

At revision nine, write five waits. Write six joins the queue before the
next commit. Predict which gate admits the one-item queue with the newer
event number and current receipt.

Run `python3 -B -m unittest test_study26.Events.test_enqueue_without_commit -v`.

Revision equality admits it because enqueue changed no data. The digest
includes both intents in order, so the event gate rejects the shorter queue.

## Next study

Can a durable client outbox recover the last acknowledged event after joint
rollback without resurrecting retired writes? Proposal only, blocked on a
synthetic client record retained independently through restart. Compare the
current gate alone with replay of the client record carrying the expected
event number, predecessor digest and operation. Use the 59 joint losses,
intact duplicates and deliberately mismatched predecessors. Require exact
uninterrupted replies, retirement, queue order and following readers on every
recoverable cut, zero duplicate effects and stops on all mismatches. Count
extra durable writes and report missing client records separately. Reject
any silent loss, intact stop or replay across an unverified predecessor.

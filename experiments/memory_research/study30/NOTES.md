# Study 30 · Binding a reply before an edit

## Evidence

Can a trusted preparation step prevent a retry from returning a substituted
reply? In four synthetic histories of 26 events, study29 delivered 149 wrong
answers across 253 pending states. Preparation reduced that to zero, at the
cost of leaving all 253 retries unresolved. This passes the refusal criterion
but provides no recovery of damaged replies.

We replaced the slot reply and recomputed its checksum at every distinct
pending write boundary. Before the server write both protocols stopped on
104/104 changes. After that write the old protocol returned 104/104 changed
replies, plus 45/45 after a separate revision write. Of these 149 failures,
56 replaced a null reply. These are dependent cuts of the same histories.

The independent counter record now atomically appends the source revision
and a SHA-256 commitment before slot overwrite. It covers that revision and
the canonical slot, including the typed event, path, predecessor, digest of
resulting snapshot and log bytes, and reply. Retry checks the plan against
the old state or checks the persisted slot. Readers wait until the counter
write clears the preparation. This models the existing typed event schedule,
without a filesystem or model.

Interrupting before and after each write gave exact retries and following
reader replay at 922/922 boundaries versus 714/714 previously. Adjacent
boundaries can coincide. All 104 duplicate retries matched. Any early reply,
stale admission, duplicate effect, blocked intact retry, changed answer or
suffix divergence fails the intervention. All 96 ordered substitutions were
blocked after publication and while pending, including relabeled pending
slots. Single server loss repaired 59/59 at unchanged revision. Shared loss
still stopped 59/59 there and 41/41 at changed revision.

Writes rose from 357 to 461. The extra 104 writes cost 6,892 logical bytes,
including a one-byte count, 32-byte anchor, one or two decimal revision
bytes and 32-byte digest per write. Peak added space was 34 bytes. This
assumes atomic variable-length replacement, ordered writes and one writer.
Physical cost and power-loss behavior remain unknown.

The strongest counterexample was replacing the trusted preparation too.
That returned a wrong reply in 1/1 trial. Rolling everything back together
also admitted old state. Neither fault is covered by independent storage.

Separately, observed text and mounted repairs parsed in 146 and 254 of 300
pairs, with 29 and 51 reference tree matches. On the separate 12-case subset,
missing-header recovery raised stock and custom text parses from 4 and 7
to 8 each. Mounted stayed at 10. Runtime and adapter differences remain.
These diagnostics establish neither functional quality nor durable recovery.
No GPU, inference equivalence or release gate was verified here.

Run `python3 -B study30.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Event 18 queues a request and returns nothing. The server write survived,
but the counter still reads 17. Predict what happens if the slot now contains
a nonempty answer with a valid checksum.

Run `python3 -B -m unittest test_study30.Recovery.test_null_reply -v`.

Study29 accepts the changed answer because the predecessor still matches.
Preparation binds even the absence of an answer. The changed retry stops.
An intact retry only advances the counter and acknowledges without enqueueing
again.

## Next study

Can a compact trusted copy of the canonical reply recover the 253 stops?
Compare digest-only preparation with a length-prefixed reply stored beside
the digest. Reconstruct only the reply and checksum, require the original
commitment to match, then atomically replace the slot. Interrupt around each
repair write. Also alter a request or result digest alongside the reply.
Reject any incorrect delivery, stale read, duplicate effect or mixed fault
accepted. Require exact recovery and suffix replay for all reply-only faults,
all intact and rollback gates retained, and report extra bytes and writes.
Proposal only, blocked on study30 verification.

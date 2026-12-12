# Study 31 · Recovering a pending edit reply

## Evidence

Can a trusted reply copy recover the retries that digest-only preparation
stopped? Across four synthetic histories of 26 events, we substituted a
reply and recomputed its checksum at 253 pending states. These are dependent
cuts of the same histories. Study30 stopped 253/253. The copy restored
253/253 exactly, including 112 nulls. Recovery succeeded after 104 slot,
104 server and 45 revision writes. All 506 interruptions immediately before
or after restoration matched the intact continuation and reader replay.

The atomic preparation adds a two-byte big-endian length and canonical JSON
reply beside the original commitment. Retry reconstructs only the reply and
checksum, checks the commitment and validates the remaining writes before
replacing the slot. The first implementation refused a changed reply with
the original checksum. Allowing either the original or recomputed checksum
recovered 253/253 additional variants with the same exact continuation.
An unrelated invalid checksum still stopped in one test.

The copy added 1,230 logical bytes across 104 preparations, at most 21 at
once, with zero additional intact writes. Restoring each primary fault once
added 253 slot writes totaling 60,466 bytes. This excludes normal completion
writes that a stopped retry never pays. Physical cost is unknown.

Any wrong delivery, stale admission, duplicate effect, failed intact retry,
suffix divergence or accepted mixed fault falsifies recovery. Changing the
request or result digest alongside the reply stopped 253/253 each. All 922
intact interruption checks across 461 writes and 104 duplicate retries held.
All 96 substitution pairs stopped in committed, pending and relabeled pending
forms. Server loss alone recovered 59/59 at unchanged revision. Shared loss
stopped 59/59 there and 41/41 at changed revision.

The strongest counterexample was forging both the trusted record and slot.
One trial delivered the wrong answer. Joint rollback still admitted old
state. After counter publication the copy is gone and 104/104 altered slots
stopped. The simulation assumes one writer and ordered atomic replacements.
It tests neither real crashes nor inference.

Separately, observed text and mounted repairs parsed in 146 and 254 of 300
pairs, with 29 and 51 reference tree matches. On the 12-case stock subset,
header recovery moved stock and custom text from 4 and 7 parses to 8 each.
Mounted stayed at 10. This motivates typed edits, but runtime and adapter
differences remain. Neither structural scores nor synthetic recovery verify
functional correctness, GPU behavior, context parity or release readiness.

Run `python3 -B study31.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Event 18 queues work and returns null. The server has advanced, the counter
has not, and a replacement answer has a valid checksum. Predict which writes
remain if retry crashes immediately after restoring the slot.

Run `python3 -B -m unittest test_study31.Recovery.test_null -v`.

Only the counter write remains before acknowledgement. The stored four-byte
null is a real answer. Restoring it reproduces the committed plan, so retry
can acknowledge without adding a second queue entry.

## Next study

Can a lost acknowledgement be recovered after the counter clears preparation?
Keep the last reply frame beside the published anchor until the next prepare.
Compare with immediate clearing on the 104 committed substitutions. Rebuild
only the reply and checksum and require the existing anchor to match. Cut
before and after replacement and retry an older event across the next edit.
Reject any stale delivery, duplicate effect, accepted mixed substitution or
rollback regression. Require 104 exact acknowledgements and suffix replays,
all pending gates retained and measured extra bytes and writes. Proposal
only, blocked on study31 verification.

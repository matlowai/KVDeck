# Study 29 · Binding the counter to the last edit

## Evidence

Can an independent digest distinguish two histories at equal event count and
revision, even during a retry? We simulated four histories of 26 events each.
For every ordered pair with different server cuts at equal count and revision,
we substituted both the server and the client slot. The count alone admitted
96/96 wrong states to readers after publication. The bound count admitted 0/96.

The independent record atomically stores the count and a SHA-256 digest over
that count, the server fingerprint and a hash of the extended client slot.
The slot includes the previous slot hash. Before advancing the count, the
server's parent fingerprint and this witness must reconstruct the old digest.
The caller repeats the original path and event number.

Immediately before advancement, both protocols rejected 96/96 substitutions.
The existing path check already stopped them. Independently, 0/96 predecessor
digests matched. When we also changed the donor path to the caller's path and
recomputed the slot checksum, count alone completed 96/96 wrong retries and
the bound version completed 0/96. These are dependent synthetic controls.

The bound protocol delivered 104/104 intact duplicates and repaired 59/59
server losses with a current slot at unchanged revision. Shared rollback
left 59/59 unresolved stops there and another 41/41 at changed revision.
Interrupting before and after each of 357 writes gave 714/714 exact retries
including replies and following readers. There were no premature replies.
Any wrong admission, duplicate effect, unexpected stop or reader divergence
rejects the corresponding gate. Adjacent interruptions can repeat a state.

Added durable payload was 32 bytes per counter and 32 per slot, 64 resident
bytes and 6,656 bytes written across 104 updates excluding initialization.
There were zero additional writes. This assumes ordered atomic writes, one
writer and an independent trusted record. Rolling all records back together
still admitted the old queue. Physical storage costs and live restarts are unknown.

**Contrary evidence.** Changing only the first reply and recomputing its
checksum after publication failed admission. Doing so before advancement
returned a wrong reply in 1/1 trial. The predecessor authenticates no new
answer. Reject the broader reply integrity claim even though the paired swaps
passed. Six passing tests include reproduction of this failure.

Separately, the observed 300 repair pairs yielded 146 text and 254 mounted
strict parses but only 29 and 51 reference tree matches. In the separate
12-case stock comparison, restoring an unambiguous missing header raised
stock parses from 4 to 8 and custom text from 7 to 8. Mounted stayed at 10.
Runtime and adapter differences remain. Neither diagnostic tests recovery
or functional correctness. No GPU measurement or release gate is claimed.

Run `python3 -B study29.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Event 18 has saved the queue containing five then six. The counter still says
17. Predict whether a reader can proceed and whether a retry must enqueue six.

Run `python3 -B -m unittest test_study29.Recovery.test_pending_witness -v`.

The reader waits. With the correct witness the retry writes only the counter
and returns the reply. A changed witness prevents even that write because the
previous slot hash no longer reconstructs the trusted digest.

## Next study

Can a typed direct edit bind the intended reply before the server changes?
Compare this protocol with an independent atomic prepare record committing
to the request, source revision, resulting bytes and reply before slot overwrite.
Use the same synthetic histories. Replace each pending reply and recompute its
checksum, then interrupt before and after every write including preparation.
Reject on any changed reply delivered, stale read, duplicate effect or blocked
intact retry. Require all altered replies refused or recovered exactly, all
intact retries and following readers identical, and all prior recovery gates
retained. Charge additional writes, bytes and unresolved stops. Proposal only.

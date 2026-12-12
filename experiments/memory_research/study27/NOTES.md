# Study 27 · Recovering the last event

## Evidence

Can an independent client outbox recover the last completed event when both
the server image and its receipt roll back one step?

In four synthetic histories of 26 events each, 59 adjacent transitions left
the data revision unchanged. The study 26 gate admitted the wrong state on
59/59 joint rollbacks. With a current client slot, replay recovered 59/59
exactly, including 48 acknowledgements, eight enqueues and three conflicting
drains. All 104 intact deliveries and 59 retries after repair ran zero events.

The simulation serializes a separate client slot before reporting completion.
It contains the expected event number, predecessor digest, operation with
fixture context, resulting digest and reply. The server stores the predecessor
digest alongside its existing receipt. Digests cover event number, image and
commit log. After the old gate passes, an exact duplicate returns the saved
reply. Only the immediately preceding matching snapshot permits execution.
Replay must reproduce both the digest and reply before publication.

We charged 104 additional client writes per 104 events across 45 commits.
The server link shares each receipt write. Each successful repair also requires
republishing one server snapshot and receipt. Atomic publication, independent
retention and a trusted client are assumptions. Checksums detect accidental
changes. No storage barriers, elapsed times or physical restarts were measured.

Any silent loss with a current slot, intact stop, duplicate effect, unverified
replay or difference in replies, retirement, queue order or following readers
falsifies recovery. We compared full snapshots and replayed each remaining
suffix against uninterrupted execution, including late retries. Replacing the
parent digest and recomputing the checksum stopped 118/118 deliveries across
old and intact images. Missing slots stopped 59/59 losses. The revision gate
blocked all 41 adjacent commit losses with a recorded predecessor.

**Strongest contrary evidence.** Rolling the client slot back with the server
silently admitted 59/59 stale states. These look exactly like valid duplicates.
Recovery fails under shared rollback. The counts describe dependent fixtures.
Concurrent writers and interruptions during client publication remain untested.

Separately, the closed live repair sample covered 289 pairs across 93 issues
and two seeds. Text and mounted arms respectively produced 142 and 250 strict
parses but only 28 and 50 reference tree matches. Fresh positions including
setup were 1,887,736 and 1,880,496. MeanGen / MaxGen / Cutoffs were
14,774.48 / 65,499 / 0 and 12,743.44 / 58,347 / 0. Known paths, shared cache,
rendering differences, exclusions and different restart mixes limit inference.
These structural scores establish neither functional correctness nor live
recovery. Release remains blocked.

Run `python3 -B study27.py` and `python3 -B -m unittest discover -v`.
Six tests passed with public fixtures.

## Teaching exercise

At revision nine the queue contains write five. Enqueuing six leaves the
revision unchanged. Both server records roll back. Predict the queue after
delivering the current client slot twice.

Run `python3 -B -m unittest test_study27.Outbox.test_queue_retry -v`.

The first delivery recognizes the predecessor and appends six. The second
matches the completed event and skips execution. The order stays five, six.

## Next study

Can a small independent event counter distinguish shared rollback from an
intact duplicate without blocking completion after an interrupted update?
Proposal only. Add a monotonic counter advanced after both records persist
and before acknowledgement. Compare against the outbox alone on the 59
shared losses and 104 intact cuts. Interrupt before and after each persistence
step and retry pending operations. Require stops on every acknowledged loss,
zero intact stops, and exact replies, retirement, queue order and following
readers after every recoverable retry. Reject any premature acknowledgement,
duplicate effect or stale admission. Count counter writes and unresolved stops
separately. Hold the counter outside the rollback domain.

# Study 20 · A four-write window during delayed acknowledgement

## Evidence

Can we bound retained replies while the other client keeps writing? Yes for
this synthetic schedule. The second client finished all 32 writes before the
gap closed. Its intermediate results changed.

We replayed study 19's 32 rounds once per arm with two clients and 64 distinct
doublings from one. Both arms retire contiguous acknowledged prefixes. The
second client acknowledges immediately. The first acknowledges issued even
writes promptly and issued odd writes in descending order after round 32.
The window counts issued writes above each client's retired prefix, including
acknowledged writes behind a hole. Each blocked round queues one intent.
After catch-up we issue in arrival order against the current parent and
acknowledge each immediately. We assume no further delay during drain.

| Measurement | Unlimited | Four |
|---|---:|---:|
| Peak retained records by client | 32, 1 | 4, 1 |
| Committed before closure by client | 32, 32 | 4, 32 |
| Stalled rounds by client | 0, 0 | 28, 0 |
| Committed after drain by client | 32, 32 | 32, 32 |
| Peak server bytes | 1207 | 152 |
| Peak queue bytes | 0 | 444 |
| Peak simultaneous total bytes | 1207 | 596 |
| Exact retained retries | 1280/1280 | 132/132 |
| Of those, still awaiting acknowledgement | 544/544 | 68/68 |
| Retired retries refused | 2688/2688 | 4032/4032 |

We sampled compact JSON after each transition. Server bytes include marks,
pending acknowledgements and receipts. The queue stores client, sequence and
action, with zero bytes when absent. The common image, allocator overhead,
transport and physical durability are excluded. The queue grew to 28 intents
and has no fixed bound. The record cap alone cannot bound variable reply sizes.

At every acknowledgement we retried all committed requests, using both old
and current parents for retired calls. Counts are repeated probes. Deferral
reduces exposure to outstanding retries. We checked each image against a clean
rebuild including the neighbor and dependent reader. A wrong commit or retry,
retry mutation, accepted retired call, extra effect or drift rejects the arm.
The window also fails above four records per client, below 32 second-client
commits before closure, without all 64 effects or without lower server peak.

The strongest contrary evidence is that 28/32 replies per client differed
across arms. Each was correct for its actual serial order. Identical doublings
mask the change at the final reader. A client expecting the original order
would fail that stronger requirement. Forcing the queued fifth write to use
its arrival parent failed the check. We assume a single writer, trusted
acknowledgements and atomic snapshots. Queue loss and concurrent edits are open.

Separately, observed closed repair batches covered 203 pairs over 89 issues
at one seed. Text and mounted strict edits parsed in 107 and 183 calls, with
21 and 32 reference tree matches. MeanGen / MaxGen / Cutoffs were
14092.92 / 65499 / 0 and 12423.66 / 58347 / 0. Including extraction, fresh
positions totaled 1350294 and 1345451. Known paths, shared cache, different
rendering and excluded returns limit inference. These aggregates establish
neither functional repair nor queue behavior. GPU effects, matched runtime
parity and release remain unverified.

Validate with `python3 -B study20.py` and `python3 -B -m unittest discover -v`.
Six tests passed, including injected retry, overflow and stale-parent faults.

## Teaching exercise

Four rounds commit eight doublings. With a window of four and two rounds
left, predict the parent of the first client's fifth write. Check with
`python3 -B -m unittest test_study20.Window.test_order -v`.

It arrives at revision 8. The second client commits twice while it waits.
Its parent at issue is therefore 10 and its reply is revision 11, value 2048.
Without the window it would have returned revision 9, value 512.

## Next study

Can a queued edit preserve a source precondition when another client changes
the target? Proposal only, blocked on adding conditional intents to this replay.
In six rounds queue a fifth edit conditional on the observed target value.
Vary the intervening writes between target changes and neighbor-only changes.
Compare unconditional parent refresh, fixed revision rejection and rechecking
the target before issue. Require exactly one application for unchanged targets
and explicit conflict with zero effects for changed targets, including retries.
Reject on any stale application, false refusal, neighbor drift or duplicate.
Require both controls to expose their predicted failure on opposite cases.

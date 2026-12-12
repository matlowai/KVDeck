# Next-reader coverage

## Evidence

Can a following reader recover every current revision after pack replacement?
One checksum-verified frozen history supplied 32 writes, 15 reads and eight
publication extractions. Replaying the revision chain yielded six changed or
new paths among 27 known paths. Comparing preparation with publication by
overlapping membership, the seven-member source pack became six. It retained
unchanged harbor.js, added one path and dropped mathx.js and mesher.js.
After all promotions, registration covered 25 of 27. Both missing paths failed
closed without matching fallback references. A stale harbor revision injected
into the replacement also failed. Accepting it would falsify pack validation.

Under fixed packing, eager publication cost 56,392 logical positions versus
37,957 immediately under deferral. The strongest contrary evidence to lasting
savings was full repayment on the first five test reads. Three promotions cost
7,169, 5,505 and 5,761. Two siblings and all five repeat reads added zero.
This comparison excludes the common synthetic edit probe and chat.

The resolver returns routing decisions over trusted metadata. The replay uses
the last known revision for omitted paths and simulates matching fallback
references. It cannot attest disk bytes, runtime residency, isolation or use.
Owner and generation are synthetic. Historical generations and a real following
turn are absent. Each changed snapshot needs a new resolver. Overlap identifies
replacement only for this history. Deletions and concurrent updates are outside
scope. The historical edit failed world verification.

The controller's split diagnostic used one greedy seed and a 65,536 output
allowance. Each arm answered twice before revision and once after, reversing
arm order on the change. Exact answers were 6/6, MeanGen 23, MaxGen 27,
Cutoffs 0. Counters balanced and owned handles were released. No answer or
release failure was reported. Text used zero fresh positions on the warm
cache. Mounted input used 765 including 193 for the stable block, 514 for two
source builds and 58 for calls. The unchanged repeat still used six fresh
positions. No reset, different templates and positions, and direct calls
outside the agent loop prevent matched attribution. This probe did not test
lost neighbors or stale fallback. Speed and release gates remain open.

Run `python3 -B -m unittest discover -v` here. Five synthetic tests pass
independently. With REPLAY_LEDGER pointing to the frozen ledger all six passed.
The optional test also uses the default evidence location when available.
Run `python3 -B coverage.py` with the ledger available for aggregate JSON.
No inference was run here.

## Teaching exercise

Two paths share a deferred pack costing seven positions. A foreign reader
requests the first path. Predict the charges when the owner then reads the
first, second and first again. Check with
`python3 -B -m unittest test_coverage.ReaderTests.test_scope_before_promotion -v`.
The foreign request fails before promotion. The owner pays seven, zero and
zero because the first accepted request promotes both members.

## Next study

Does preserving omitted neighbors in a separate pack reduce total fresh
positions when only one is needed? After separate approval, compare that
intervention with revision-checked text fallback on identical edits and
ordered readers demanding neither, one or both neighbors. Match initial cache
state, rendered evidence, positions and stopping rules. Charge preparation,
publication and all reads through a repeat. Equal or higher paired fresh
totals on single-neighbor demand falsify the savings prediction. Accept only
with lower paired totals in both arm orders for that demand, reconciled
counters, identical verified answers, zero stale or foreign reads and no
repeat builds. Report the other demand levels separately.

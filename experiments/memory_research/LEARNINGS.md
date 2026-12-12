# Memory economics research log

Each branch commit adds one offline milestone. Read its NOTES.md for the observation, counterexample, test command, remaining uncertainty and next step. Synthetic checks do not count toward release parity.

## Starting evidence

The historical matched edit combined chat and publication. Of 124,307 fresh KVDeck positions, 35,771 were preparation. The remaining 88,536 cannot be assigned exactly to individual requests. Ordinary pi used 46,682 fresh positions on a different trajectory. Both submissions had correctness failures.

In fixed packing, deferring three unchanged blocks initially avoids 18,435 logical extraction positions. The next reader pays them all back if all three are demanded. Revision-matched references reduce isolated read payloads by 12,517 tokens before wrappers. Neither result establishes measured latency or fresh prefill savings.

The independent research track covers selective reconsideration. Release readiness depends on validated parity, isolation, recovery, regression evidence and review.

## capture

# Capture contract

A missing cache count leaves fresh input unknown. Treating it as zero hits silently converts a logical token count into a physical measurement. The recorder distinguishes absent counts from zero and binds ordered evidence to a digest. Swapping the revision order invalidates the pair.

Run from this node with `python3 -B -m unittest discover -v`. Synthetic controls cover missing and invalid counts, redaction and order. The caller still has to establish that the supplied evidence actually corresponds to transmitted bytes. Next join counter snapshots to the request ledger.

## phases

# Phase journal

The synthetic publication admits one extraction and completes zero chats.
Four padded body positions, two primer positions and one sentinel cost seven
logical positions. Five are fresh and two cached. Generation adds one output.
The following reader adds five logical positions and zero fresh positions.
These observations describe accounting only.

A falsifier is a successful journal after moving one cached position to fresh
on the reader while keeping both engine snapshots fixed. Logical input still
balances. The split control rejects that change.

Run from this node with `python3 -B -m unittest discover -v`.

## Contract and gaps

Pass capture rows and ordered intervals to `journal` for one serialized stream.
Both use half-open start and end times in common integer ticks. Each interval
supplies a phase, ordered request_ids and cumulative before and after metric
maps. Intervals must touch. Repeated phases are allowed. The caller determines
the span and must check coverage before claiming a complete run.

Chat is the default request kind. Mark extractions with kind extract and supply
body, primer and sentinel counts alongside capture usage. Use an explicit zero
primer for the initial primer build. Prepare and publication admit extractions,
tools and release are server-idle, and follow-up can include both kinds.
A failed join invalidates the supplied span. Receipts omit request keys.

The historical combined turn lacks separate boundaries, wire identities and
per-request cache splits. Aggregate balance cannot recover them. Snapshots
also cannot expose a reset that catches up between observations. The journal
trusts the supplied clock, request labels and extraction breakdown.

Next compare independently recorded publication boundaries and reader usage
against a complete capture when available. Require every request to reconcile
once before reporting a phase split.

## Live GPU pilot | revision retrieval

The question asks for the first function called inside the world generation hook. The changed fixture renames that call in memory. This is literal recall, with no game edits. Both orders passed, but the second pair inherits prefix state from the first. Zero fresh text positions in that pair cannot be attributed to arm order. Compare split publication and a cross-file execution-order question next. Check usage against server deltas before claiming parity.

### Live GPU diagnostic · identifier · CD

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 25.50, MaxGen 27, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| C00 | 474 | 13 | 27 | 104.94 |
| C01 | 0 | 487 | 27 | 57.46 |
| anchor | 52 | 13 | 1 | 29.93 |
| source0 | 449 | 64 | 1 | 39.55 |
| D00 | 26 | 512 | 26 | 79.11 |
| D01 | 6 | 532 | 19 | 56.57 |
| source1 | 449 | 64 | 1 | 39.86 |
| D10 | 26 | 512 | 27 | 91.36 |
| C10 | 474 | 13 | 27 | 83.09 |

Fresh positions including all extractions were 948 for text and 1008 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.

### Live GPU diagnostic · identifier · DC

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 25.67, MaxGen 27, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| anchor | 0 | 65 | 1 | 16.96 |
| source0 | 449 | 64 | 1 | 36.79 |
| D00 | 26 | 512 | 27 | 76.00 |
| D01 | 6 | 532 | 27 | 76.72 |
| C00 | 0 | 487 | 27 | 56.53 |
| C01 | 0 | 487 | 27 | 57.94 |
| C10 | 0 | 487 | 27 | 50.58 |
| source1 | 449 | 64 | 1 | 40.64 |
| D10 | 26 | 512 | 19 | 62.43 |

Fresh positions including all extractions were 0 for text and 956 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.

## transport

# Offline transport

The synthetic chat pair consumed six logical positions and generated eight
tokens. C reported zero hits and three fresh positions. D reported two hits
and one fresh position. Each first reasoning delta arrived three ticks after
start and the terminal marker arrived at eight. A role delta did not start
the token clock. Both streams stopped normally.

A falsifier would be an accepted pair after reversing the revisions or
changing the template on one side. Both changes failed. Moving one fresh
position to cached in the counter snapshot also failed despite unchanged
logical input. Missing cache detail leaves both physical counts unknown.
Missing final usage, missing stop information and incomplete streams fail
recording. A length cutoff remains visible and fails comparison.

Run `python3 -B -m unittest discover -v` here with the parent lab and
checkout on PYTHONPATH. Seven tests passed locally, including the optional
Studio test. It skips when adapter source is unavailable.

## Integration boundary

Feed record one timestamped byte line at a time from a single request in
a common integer clock. The supported subset has single-line JSON events,
one choice, final usage and a terminal marker. TTFT measures client arrival
of reasoning, content or a tool delta. It stays unknown without such a
delta. Elapsed time ends at the marker. Neither measures server execution.

Use the returned pseudonymous keys in journal intervals. Keep hashes local
because predictable inputs can be guessed. The evidence digest covers the
ordered revisions, messages, template, positions, tokens, tools and sampling.
Callers must bind these to actual rendered inputs and mount generations.
The parser trusts stream routing and supplied clocks. Matching stops and
balanced counters establish neither answer quality nor tool equivalence.
The pair helper covers serialized chat or following reader calls only.
A complete run still needs independent preparation, publication, tool and
release intervals joined through the phase journal.

Both local Studio stream methods parsed the synthetic response with payload
construction and request I/O mocked. Both returned final prompt and generation
counts and the stop reason. Source inspection found only the mounted path
explicitly requests streamed usage. Neither completion event carries the
cache split. Both can substitute estimates or defaults for missing fields.
Capture before that conversion. Payload rendering, real mounts, overlapping
requests and the agent loop remain untested.

## Controller sequence diagnostic

The controller measured one greedy seed with a 65,536 output allowance.
D ran before C on the original revision with two calls each. The changed
revision had one call each in reverse order. All six answers were exact.
MeanGen was 65.83, MaxGen 119 and Cutoffs 0. Counters balanced and owned
handles were released. No answer or lifecycle failure was reported.

Including extraction, D used 974 fresh positions against 966 for C.
D spent 898 on the two source builds and 76 on calls. The anchor reused
all 65 positions. The unchanged repeat still required six fresh positions
for D and zero for C. The cache was never reset. Templates and positions
differed, so this diagnostic fails matched input eligibility. Direct calls
outside the agent loop cannot establish transport parity, a speed advantage
or release readiness. No inference was run for this node.

Next bind both outbound renderings to ordered revision and position evidence,
request final usage on both paths and join independent counter boundaries.
Require unchanged reuse and stale revision refusal before attributing costs
to a verified following reader.

### Live GPU diagnostic · sequence · DC

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 65.83, MaxGen 119, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| anchor | 0 | 65 | 1 | 16.39 |
| source0 | 449 | 64 | 1 | 39.78 |
| D00 | 35 | 512 | 77 | 148.40 |
| D01 | 6 | 541 | 67 | 148.23 |
| C00 | 483 | 13 | 33 | 112.31 |
| C01 | 0 | 496 | 33 | 76.81 |
| C10 | 483 | 13 | 119 | 257.09 |
| source1 | 449 | 64 | 1 | 39.94 |
| D10 | 35 | 512 | 66 | 128.82 |

Fresh positions including all extractions were 966 for text and 974 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.

## coverage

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

### Live GPU diagnostic · split · CD

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 23.00, MaxGen 27, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| C00 | 0 | 487 | 27 | 69.18 |
| C01 | 0 | 487 | 27 | 57.72 |
| anchor | 0 | 65 | 1 | 5.52 |
| stable | 193 | 64 | 1 | 34.41 |
| source0 | 257 | 64 | 1 | 32.44 |
| D00 | 26 | 512 | 19 | 73.22 |
| D01 | 6 | 532 | 19 | 56.55 |
| source1 | 257 | 64 | 1 | 34.95 |
| D10 | 26 | 512 | 19 | 72.95 |
| C10 | 0 | 487 | 27 | 50.78 |

Fresh positions including all extractions were 0 for text and 765 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.

## economics

# Paired reader economics

## Evidence

When does mounted KV repay its initial cost against equally warmed selected
text while preserving the verified outcome?

The controller ran one greedy seed with a 65,536 output allowance. Mounted
went first for two original calls per arm, then text went first for one
changed call per arm. Each arm answered 3/3 exactly. MeanGen 23, MaxGen 27,
Cutoffs 0. Counters balanced and owned handles were released. No answer or
release failure was reported.

The strongest evidence against repayment in this sample is that text used
zero fresh positions across all three calls. Mounted used 765 including 193
for stable material, 514 for two source builds and 58 for calls. Even the
unchanged repeat used six fresh positions and took 59.15 ms versus 57.15 ms
for text. Mounted generated fewer tokens per answer, 19 versus 27. This
single shared cache had no reset. Templates and positions differed. Direct
calls bypassed the agent loop. Zero of three call pairs qualify for matched
attribution. Cold cost, verified edit publication and independent following
readers remain unmeasured. No inference ran in this node.

Historical B/E changed policy, tools and trajectory together. Both outcomes
failed verification and per-request usage is incomplete. Zero verified pairs
means no cost per success or causal crossover. The coverage replay's 18,435
deferred logical positions were fully repaid under full demand. Their fresh
cost remains unknown.

The offline analyzer accepts one complete C/D pair. It reconciles serialized
phase journals against counters and checks matched chat evidence, stops,
controls, outcomes and ordered revision references. Preparation precedes
a cold call and its identical warm repeat, then tools, publication, release
and one terminal call per reader. The manifest specifies ordered builds by
pack generation and logical size, the current resolver snapshot and reader
count. Promotion extractions precede the reader call. Their measured usage
and time already enter the interval totals. Accepting a second extraction
for the same pack generation would falsify the accounting rule.

The caller must attest the actual reset schedule, common clock, transmitted
bytes, complete manifest, verification and absence of hidden failures.
Cold labels alone cannot prove cache state. Concurrent calls, multiple edits
and autonomous tool loops are outside this contract. No release gate closes.

Run `python3 -B -m unittest discover -v` here. Seven synthetic tests run
without private evidence. An eighth checks historical rejection when the
optional ledger is available.

## Teaching exercise

In the synthetic pair, mounted starts six fresh positions behind including
publication. Each text reader spends six. Mounted spends one per reader plus
a first-use extraction of four logical positions with one cache hit. Predict
the first break-even reader. Run
`python3 -B -m unittest test_economics.Economics.test_repayment -v`.

The first reader saves two because promotion adds three fresh positions.
The second saves five because its sibling is resident. Mounted excess goes
from six to four to minus one to minus six. Fresh work crosses at reader two.
Wall excess in ticks goes from two to two to one to zero, tying at three.
A tie counts as break-even. A later reversal can erase an early advantage,
so check final savings too. No crossing within the sample leaves the index
unknown.

## Next study

Does a verified cache reset change whether mounted input repays its build
by the third reader? After separate approval, compare reset and prewarmed
starts, each with selected text as control and mounted KV as intervention.
Use both arm orders, identical rendered evidence and positions, one edit,
then a first demand, sibling demand and repeat. Record warmup separately
and charge all in-span builds and promotions. Predict strictly lower total
mounted fresh work by reader three only after reset. A nonpositive saving
after reset or positive saving when prewarmed falsifies that pattern.
Accept only if both orders reproduce it with reconciled usage, verified
equal outcomes, stale refusal, no repeat builds and no cutoffs. Report
elapsed time independently. This proposal depends on matched live capture.

### Live GPU diagnostic · split · DC

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 6/6. MeanGen 23.00, MaxGen 27, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| anchor | 0 | 65 | 1 | 16.30 |
| stable | 193 | 64 | 1 | 34.41 |
| source0 | 257 | 64 | 1 | 34.84 |
| D00 | 26 | 512 | 19 | 72.66 |
| D01 | 6 | 532 | 19 | 59.15 |
| C00 | 0 | 487 | 27 | 58.02 |
| C01 | 0 | 487 | 27 | 57.15 |
| C10 | 0 | 487 | 27 | 51.02 |
| source1 | 257 | 64 | 1 | 34.91 |
| D10 | 26 | 512 | 19 | 71.27 |

Fresh positions including all extractions were 0 for text and 765 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.

## screen

# Candidate screen

## Evidence

Does the saved comparison support competitive verified completion against ordinary pi?
In one historical pair out of five required, pi verified 0/1 and KVDeck
verified 0/1. The common timing sample was 0/1. A late overwrite removed
the reeds and pi failed return home after loading. The median is undefined.
The arms also differed in tools and stopping rules. The screen is blocked.

The strongest favorable evidence is six correct answers in six split
diagnostic calls. That tests retrieval with different renderings on a warm
server. It supplies no verified edit, restart or private reader comparison.

Run `python3 -B -m unittest discover -v` here. Seven synthetic tests pass.
The eighth also passed with REPLAY_LEDGER supplied. Without a ledger the
historical test skips and provides no evidence of readiness.

### Contract and limits

Call `screen(plan, evidence)` with decoded records shaped like the synthetic
fixture. Freeze an independent current plan. Its positive epoch must change
with the build, verifier, task, controls or run cohort. Scope binds each
receipt to its slot. Positive suite pins denote immutable versions including
subset and scoring protocol. Pin the accepted economics replay digest
independently. The replay verifies fixed C/D accounting, while matched B/D
receipts attest equal task, seed, model, tools, sampling and agent loop
within each alternating pair. Elapsed milliseconds include preparation
through verification. Reject fallback runs pending comparable accounting.

Every world check must report an explicit boolean. A measured failure
counts against the lane. An absent result invalidates the sample.
A KV-only failure requires review. Compare lane medians on the same joint
successes. Require at least four candidate passes, at least as many as pi,
and at most 110 percent of pi time. Faster qualifies.

The caller must authenticate receipts, reject duplicate input keys, verify
pins and establish real execution, completeness and freshness. Relabeled
records can fool this check. It trusts regression, parity, isolation and
gameplay attestations. No live parity, benchmark rerun, recovery, isolation
or release approval follows from synthetic acceptance. Selective
reconsideration remains independent and contributes no release credit.

## Teaching exercise

Four common successes take 100 ms each for pi and 110 ms each for KVDeck.
Both fail the fifth. Predict the result if two candidate times rise by
one millisecond. Run `python3 -B -m unittest test_screen.Screen.test_boundary -v`.
The original tie at the limit passes. The middle two times then average
110.5 ms, which fails. Acceptance after that change would falsify the
timing rule.

## Next study

Can a verifier detect a late overwrite that passes an early world check?
After separate approval and matched capture, compare an early-only control
with independent camera and saved-edit checks after generation, editing
and reload. Use five paired intact and deliberately overwritten fixtures
with identical starting states. Predict fewer false passes without extra
false failures. Equal or higher false passes or any added false failure
falsifies the prediction. Accept only with all five corruptions detected,
all five intact controls retained, complete current receipts and at least
one missed corruption under early-only verification. Proposal only.

## review

# Offline review

## Evidence

Can the composed checks distinguish a valid comparison from a cheaper or
apparently correct one with missing support?

One intact synthetic replay passed through stream parsing, capture, phase
reconciliation, revision resolution, reader accounting and the candidate
screen. It had five paired calls across two lanes, three mounted extractions
and five separate synthetic baseline versus candidate trials. All 10 of 10
single fault variants failed. Truncation failed parsing. Missing cache counts
and counter drift failed attribution. Position drift, cutoff, a stale read
shared by both arms and a misassigned promotion failed replay. A privacy
failure, matched model substitution and a late overwrite failed the screen.
Even a reviewed 4/5 lost against 5/5. Accepting any variant falsifies this
integration check.

Run `python3 -B review.py` and `python3 -B -m unittest discover -v` here.
Eight tests passed. With REPLAY_LEDGER supplied the optional historical check
also reproduced two missing neighbors and 18,435 deferred logical positions.
Absent default data means no historical check. The reference digest comes
from a separate intact build of the same public fixture. Synthetic receipts
test wiring and trust supplied counters, content bindings and verifier flags.
They cannot authenticate execution or detect a shared fixture defect.

Historical comparator, one edit pair. All 131 requests balanced in aggregate.
Mounted used 124,307 fresh positions against ordinary pi's 46,682 with
different tools and stopping rules. Mounted lost vegetation after a late
overwrite and pi failed return home after reload. Zero of two lanes verified,
so cost per success and paired timing are undefined. Request splits and a
real next reader are missing. Fixed history covered 25/27 paths after
replacement. Five simulated demands repaid all 18,435 positions deferred
from 56,392 to 37,957. Five repeats added zero under assumed residency.

The strongest contrary evidence to a persistent mounted cost penalty is
the prior packed order probe. Three calls per arm used 974 mounted versus
966 text fresh positions including builds, with 6/6 exact answers, MeanGen
65.83, MaxGen 119, Cutoffs 0. The earlier split retrieval probe in the same
arm order used 765 versus zero with 6/6 exact, MeanGen 23, MaxGen 27,
Cutoffs 0. The question changed, the cache was shared and warm, and templates
and positions differed. Neither probe establishes edit parity or a layout
effect. This review ran offline only.

### Proposed live protocol and release blockers

1. After separate authorization, freeze build, verifier, suite versions,
task, source revisions, permissions, seeds, model, adapter, sampler and
tool schema. Use the same pi loop for B ordinary prefix caching, C ordered
selected text and D mounted selection. Allow 900 seconds per lane, 65,536
output tokens and context for maximum input plus that allowance. No round
cap. Authenticate fresh scoped receipts and pin the accepted replay
independently. Stop on missing or duplicate evidence.
2. Before autonomous scoring, replay fixed tools in CD and DC order from
verified equal reset states. Repeat with equal prewarming. Compare actual
ordered bytes, roles, tokens, positions, padding, template and tools against
canonical full prefill. Record composition mode and served generations.
Run unchanged twice, no-op, then the recorded edit. Vary publication alone
across eager, dirty only and first demand. Separately compare full reads
with revision matched windows, preserving dirty and explicit full reads.
Require both omitted neighbors, unchanged sibling, stale refusal, new
value visibility and use, no repeat build or unintended eviction.
3. Serialize preparation, calls, tools, publication, release and following
reads. Join each request once to before and after counters. Record logical,
fresh, cached, generated, tool lengths, first token delay, elapsed time,
peak pages, eviction, stop, MeanGen, MaxGen and Cutoffs. Charge first demand,
sibling, remaining tests and repeats through final release. Report fresh and
wall crossings separately and totals per verified outcome. Reject savings
erased by repayment. Block on overlap without attribution, fallback, cutoff,
leakage or unreleased handles.
4. After parity, run five paired seeds on a held-out edit, alternating BD
and DB starting BD, with C on the same seeds and equal starts. Preserve all
failures. Check hidden outcomes after all generators, edits and save/load,
including restored edits, return home, spawn, input, targeting, placement,
removal, independent modifications and blind camera checks for reeds and
multiple crystals. Include deliberate late overwrite and unchanged controls.
Require D at least 4/5 and no fewer than B, review every D-only loss and
require common successes with D median elapsed at most 110 percent of B
on that same subset. Diagnose selection with B/C and execution with C/D.
5. Release remains blocked on those measurements, pinned comparable
FeatureBench-Lite, SWE-bench subset and long-context CodeBench reruns without
regression, restart restoration, stale handle rejection, private canaries,
private edits and delayed adoption across one, two and four readers for
sharing claims. Require installation, licensing, safety, rollback and
owner signoff. A passing screen alone grants no approval.

### Separate selective reconsideration control

After isolation and single reader parity, freeze a proposal, decision
dependencies and unrelated edits. Have a second reader reveal a conflicting
late writer before commit. Include unrelated updates and reversed notice
order. Compare clean restart, portable factual text correction, full rewind
and native repair from the checkpoint before the earliest invalid decision.
Invalidate descendants, retain independent work and recheck against the
current revision before any action. Match information, budgets and seeds.
Score localization, unrelated work retained, discarded tokens, total fresh
work, time and final hidden checks. Require equal verified recovery with
less discarded work than each control and zero stale actions. Wrong premise,
lost independent edits or stale commit defeats the claim. No release credit.

## Teaching exercise

Mounted starts six fresh positions behind. The first reader saves five
before paying three fresh for a four position promotion. Predict when the
sibling and repeat, each saving five, recover the deficit. Does time improve?

Run `python3 -B -m unittest test_review.Review.test_repayment -v`.
The deficit runs 6, 4, −1, −6. The sibling crosses at reader two because
the pack is already present. Elapsed excess runs 2, 2, 1, 0 ticks. Reader
three only ties on time.

## Next study

Can splitting stable material from the changed block reduce mounted rebuild
work without losing cross-file generator order on the changed revision?
After review and controller admission, use the earlier packed DC sequence
as historical control. Keep excerpts, question, model, greedy seed, allowance
and warm schedule fixed. Run mounted then text twice on the original and
reverse on the change. Change only packing. Predict one stable build,
changed extraction below 449 fresh positions and total mounted fresh below
974 including all builds. Either missed bound, stable rebuild or any wrong
answer falsifies the prediction. Require 6/6 exact, balanced counters,
zero cutoffs and verified release of all handles. Report text drift from
966, generation and wall separately. Unmatched inputs invalidate comparison.
Shared cache history limits this to a diagnostic. No speed or release claim.

GPU split sequence DC

## study01

# Study 01 · Splitting stable context

## Evidence

Does splitting reduce mounted rebuild work while preserving cross-file
generator order? **The joint prediction failed.** Both split mounted answers
on the original revision failed exact scoring. The changed mounted answer
passed. Scoring only the edit would hide both failures.

The controller measured one greedy seed per layout, with a 65,536 output
allowance. Each sequence ran mounted twice then text twice on the original,
then text and mounted once each on the change. These are dependent calls.
The historical packed control and split run matched on model, both ordered
revision digests and all three text payload digests. The probe uses a common
question and sampling settings. The intended change was packing alone.

| Layout | Exact text | Exact mounted | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|
| Packed | 3/3 | 3/3 | 65.83 | 119 | 0 |
| Split | 3/3 | 1/3 | 94.33 | 138 | 0 |

Generation statistics above cover six answers per sequence. Totals below
include all builds on the mounted side. Wall is summed request time in
milliseconds, excluding release.

| Layout | Fresh text | Fresh mounted | Generated text | Generated mounted | Wall text | Wall mounted |
|---|---:|---:|---:|---:|---:|---:|
| Packed | 966 | 974 | 185 | 213 | 446.21 | 521.56 |
| Split | 0 | 783 | 185 | 385 | 374.07 | 929.57 |

The strongest evidence for splitting is the changed extraction dropping
from 449 to 257 fresh positions. One stable build cost 193, making initial
construction 450 versus 449. Both anchors cost zero fresh and mounted chats
cost 76 per sequence. Thus 192 saved on change minus one extra upfront
explains all 191 saved overall. Both strict bounds passed. Both runs had
balanced counters and verified owned handle release. Any rebuild of stable
material, missed bound or wrong answer defeats the prediction. Split scored
4/6 against the required 6/6.

Text drift was −966. Mounted excess over text grew from 8 to 783, a shift
of 775 despite the smaller build. Shared warm history without reset leaves
starting state uncontrolled. Templates and positions differ across arms.
These direct calls cannot establish equivalent context, a causal packing
effect, speed, or release readiness. Exact misses alone cannot diagnose
stale state or distinguish formatting from reasoning errors. Canonical
prefill, real agent edits, isolation and restart remain untested here.

I applied the offline audit to both controller summaries. It checks schedule,
counts and gates, trusting supplied provenance and lifecycle reports. Missing
or unmatched evidence blocks comparison. No new inference ran. Public
fixtures are synthetic. Run `python3 -B -m unittest discover -v` for six
tests including equality at each bound, a repeated build and missing evidence.

## Teaching exercise

Suppose packed mounted work is 974 and text costs 966. Split builds cost
100 plus twice 300, mounted calls cost 76 and text costs zero. Predict the
change in mounted excess if every answer passes.

Run `python3 -B -m unittest test_study01.Audit.test_drift -v`.
Split costs 776, saving 198 mounted positions. Text saves 966, so the gap
widens by 768. A build saving alone cannot establish an advantage over text.

## Next study

Do both original mounted misses persist when text goes first? After study
verification and controller admission, reverse arm order only for split
packing. Run text twice then mounted twice on the original, mounted then
text on the change. Hold both revisions, question, model, greedy seed,
allowance and warm policy fixed. Use split mounted-first as primary control
and packed mounted-first as historical quality and cost reference.

Predict both original mounted calls recover and all six answers are exact.
Either original miss falsifies full recovery. Any miss fails quality.
Require matched inputs, balanced counters, one stable build, zero cutoffs
and verified release. Report exact by arm and revision, fresh including
builds, generation and wall separately. Retain the 449 and 974 strict
mounted bounds as separate cost checks. Missing evidence blocks scoring.
Shared history and absent packed reverse order prevent causal attribution.
No release credit.

GPU split sequence CD

### Live GPU diagnostic · split_sequence · DC

One seed (42), WARMIND Qwen4 35B A3B DUO, greedy, 65,536 output allowance. C is text and D is a mounted prefix. Each received the same source excerpts and question, twice on the original then once on the changed revision in reverse arm order. No cache reset. The templates and positions differ. These are direct calls, outside the pi loop.

Exact answers 4/6. MeanGen 94.33, MaxGen 138, Cutoffs 0. Counters balanced and owned handles released.

| Phase | Fresh | Reused | Generated | Wall ms |
|---|---:|---:|---:|---:|
| anchor | 0 | 65 | 1 | 12.96 |
| stable | 193 | 64 | 1 | 34.32 |
| source0 | 257 | 64 | 1 | 34.86 |
| D00 | 35 | 512 | 116 | 264.62 |
| D01 | 6 | 541 | 138 | 288.87 |
| C00 | 0 | 496 | 33 | 76.57 |
| C01 | 0 | 496 | 33 | 76.75 |
| C10 | 0 | 496 | 119 | 220.75 |
| source1 | 257 | 64 | 1 | 34.17 |
| D10 | 35 | 512 | 127 | 259.77 |

Fresh positions including all extractions were 0 for text and 783 for KV. No speedup or release conclusion. The two digits indicate revision and repetition.

## study02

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

### Live check deferred

Service availability or headroom insufficient. No new trial. Keep the question open.

## Python repair pilot

# Live repair study | cumulative checkpoint

This study asks whether a model can propose precise Python edits from selected source. It uses known changed paths to localize each issue. Reference patches and test solutions are withheld from the prompt. Code generated by the model is never run. A strict SEARCH match, successful parse or exact reference syntax tree is not functional issue resolution.

The text and mounted arms receive the same selection, issue and seed. Templates, positions and padding differ. Cache state is shared. Each request permits 69,632 output tokens. The first pilot is one SymPy issue, four seeds (42–45), text then mounted. The queue varies lexical budgets and whole-file selection over eligible local revisions. Compare within issue and seed.

| Sample | Arm | Calls | Strict edits applied | Parseable | Reference AST | Fresh chat | MeanGen | MaxGen | Cutoffs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot | C | 4 | 1 | 1 | 0 | 25408 | 33598.75 | 56639 | 0 |
| pilot | D | 4 | 1 | 1 | 0 | 4100 | 35320.25 | 61654 | 0 |

Add 5429 fresh extraction positions to mounted pilot cost. Closed nonpilot batches add 0 fresh extraction positions across 0 pairs, 0 issues and 0 seeds. In-flight and unbalanced batches are excluded. No benchmark pass rate or release claim follows.

## Pilot interpretation

On SymPy issue 17318, four ordinary text calls consumed 25,408 fresh positions. Four mounted calls consumed 4,100 plus 5,429 to build the primed context, for 9,529 total. Both produced one strictly applicable and parseable edit in four attempts. Neither produced an exact reference AST. The selection used a 16,000 character lexical budget on known changed paths. The same question and selection were reused for four sampling seeds per arm. Calls within each arm ran concurrently. Text ran first. There was no global cache reset. These numbers do not isolate the benefit of the transport.

## Teaching exercise

Would the mounted result still look cheaper if generation is included? The text calls generated 134,395 positions. Mounted calls generated 141,281, plus two extraction outputs. Summing input misses and generation gives 159,803 versus 150,812. Those sums do not measure elapsed time, since decode and prefill have different costs. A patch that parses is also insufficient to establish a correct fix.

## Next study

Check whether output-format violations, missing source windows or genuine semantic errors explain the low strict score. Keep the original score frozen. Compare an independent reparse against malformed, ambiguous and stale negative controls before considering any more permissive metric. Evaluate functional outcomes separately before any release decision.

## study03

# Study 03 · Do equal repair counts imply paired agreement?

## Evidence

The controller deferred the repeat request. The earlier deferral recorded
insufficient headroom. Both order slots have been requested. There are
zero of six reverse calls to score. Mounted-first split missed both original
mounted answers and retained the changed answer. Packed passed all six.
Neither recovery nor unchanged usage can be inferred. Either original miss
would refute recovery and any mounted chat count change would refute usage
equality independently. All prior quality, cost and receipt gates remain
open for reversal. No new inference ran.

The independent closed pilot paired selected text with mounted context on
one issue across four seeds. No other closed pairs were available. Each
arm applied and parsed one edit in four and matched zero reference trees.
**At least two and at most three of four pairs failed strict application
in both arms.** Thus a failure confined to one representation cannot
explain all misses. The strongest contrary possibility for paired parity
is that different seeds succeeded, giving one loss in each direction.
Common parseable pairs range from zero to one. Common reference matches
are exactly zero. These are sharp bounds from marginal counts, obtained
by placing successes on disjoint or overlapping seeds. No seed assignments
were observed. Tests enumerate all binary pairs through five seeds.

| Arm | Fresh including setup | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|
| Text | 25408 | 33598.75 | 56639 | 0 |
| Mounted | 9529 | 35320.25 | 61654 | 0 |

Mounted includes 5429 extraction positions. Lower aggregate fresh cost
does not establish savings on paired successes. Known changed paths,
shared cache, text first, differing templates, padding and positions
limit attribution. Repeated seeds do not provide independent issues.

I tested a synthetic single-edit diagnostic that removes one outer JSON
fence while retaining the raw score. A wrapped exact edit recovered a
reference match. Stale revision, absent literal, overlapping matches,
malformed envelopes, unchanged text, broken syntax and a parseable wrong
edit all failed to earn that match. Any such false match falsifies the
diagnostic on these controls. Revision labels are caller attestations.
This toy grammar does not replicate the live parser. No live failure
cause, functional outcome, latency benefit or release readiness is known.

Six tests passed with `python3 -B -m unittest discover -v`.

## Teaching exercise

Suppose a search needs two adjacent copies of a letter and the source
has three in a row. Predict whether removing a wrapper allows the edit.
Run `python3 -B -m unittest test_study03.Repair.test_grounding -v`.
The first and last matches start one character apart. Counting only
nonoverlapping occurrences would report one and silently choose a target.
The diagnostic rejects the ambiguity.

## Next study

How many strict rejections survive removal of an outer formatting wrapper
because the requested source is missing from the selection? Proposed,
blocked on independently verified aggregate instrumentation in the repair
lane. Freeze strict scores and compare raw parsing with wrapper removal
on the same closed calls. For uniquely decoded searches, count exact
occurrences in selected windows and the full pinned source separately.
Report paired counts by issue and seed, including undecodable, ambiguous,
stale and missing cases. Predict at least one strict rejection with zero
selected hits and exactly one full-source hit. Zero such cases with complete
coverage falsifies that prediction. Require reconciled denominators,
unchanged strict scores and zero false recoveries on stale, duplicate and
malformed controls. Missing evidence blocks scoring. Keep reference trees
and blind functional checks separate.

### Live check deferred

This split sequence order was already requested. Use the earlier receipt. No new trial.

## study04

# Study 04 · Can a search cross a gap?

## Evidence

Does any strict rejection have zero selected hits and exactly one pinned
source hit after allowing one outer wrapper? The cumulative closed receipt
contains five pairs, ten calls and seven strict rejections. Text applied
one of five and mounted two of five. All three applications parsed and
none matched the reference tree. The four pilot pairs had one application
per arm. In the additional pair only mounted applied. That discordance
despite shared selection is the strongest counterpoint to a common missing
window explanation. The arms could have requested different literals.

**Zero of seven rejections have reported paired decoding and hit counts.**
The live prediction is blocked. Complete verified coverage with zero such
cases would falsify it. Synthetic completions with identical strict margins
admit both zero and seven omissions, even holding wrapper status fixed.
The pilot pairing in those examples is hypothetical. Excluded calls,
known changed paths, shared cache and rendering differences limit inference.
No functional checks, runtime parity, GPU measurement by this study or
release credit. Both earlier order requests are spent.

| Closed sample | Arm | MeanGen | MaxGen | Cutoffs |
|---|---|---:|---:|---:|
| Pilot | Text | 33598.75 | 56639 | 0 |
| Pilot | Mounted | 35320.25 | 61654 | 0 |
| Additional | Text | 61839 | 61839 | 0 |
| Additional | Mounted | 18743 | 18743 | 0 |

**Synthetic measurement.** Cross all 16 four-letter strings over two
symbols with all four two-letter searches. Render only the first and last
characters as separate windows. Of 64 combinations, 30 have exactly one
full hit. Joining the windows falsely reports visibility in 10 of those
30. Counting distinct source starts wholly inside a single window gives
zero visible in 30, as required by window length. This deliberately severe
control measures a possible scoring error. Live window handling is unknown.

The instrument assumes one pinned file, character offsets and separately
rendered spans. It counts overlapping hits and deduplicates repeated spans.
The prior synthetic scorer can recover a reference match even when the
matching span was never shown. Coverage is a separate diagnostic. No edit
is promoted. Stale and undecodable cases retain null counts. Missing cells,
invalid counts and strict drift block aggregation. Independent pairing,
revision checks, parser fidelity and completeness of the frozen roster
remain external requirements. An omission alone cannot establish causation.

Validate from this directory with `python3 -B -m unittest discover -v`.

## Teaching exercise

Take the string `aabb` and show only its first and last letters. Predict
whether `ab` is visible. Run
`python3 -B -m unittest test_study04.Coverage.test_gap -v`.
Joining yields `ab`, but the sole real match occupies the middle two
positions. Neither window contains it. The test checks every such input.

## Next study

Do split windows hide otherwise fully selected searches at adjacent
boundaries? Proposed only, blocked on independently verified span and
rendering aggregates for closed matched calls. Freeze strict outcomes,
decoded searches and revisions. Compare separate spans with coalescing
only contiguous, byte-preserving spans in source order with no intervening
rendered text. Count newly visible unique searches per rejected call by
arm and pair, retaining stale, ambiguous and undecodable totals. Predict
at least one adjacent boundary miss. Zero with complete coverage falsifies
it. Require unchanged strict scores, reconciliation to the frozen roster,
agreement with an independent rendered-byte check and zero false visibility
across gaps, separators, reordered spans or stale revisions. Keep blind
functional verification separate.

## study05

# Study 05 · Search visibility at a split

## Evidence

Can separate windows hide a unique exact search even when all its bytes
are rendered together? The closed receipt covers four pilot pairs and one
additional pair. Text applied 1/5 and mounted applied 2/5. All three edits
parsed and zero matched the reference tree. **Zero of seven rejections
have verified span and rendering counts.** The predicted live boundary
miss remains untested. Zero gains with complete verified coverage would
falsify it. The additional pair is contrary evidence for a common selection
failure. Only mounted applied despite shared selection. Searches and
rendering could differ.

| Sample | Arm | MeanGen | MaxGen | Cutoffs | Minimum rejected generation |
|---|---|---:|---:|---:|---:|
| Pilot | Text | 33598.75 | 56639 | 0 | 77756 |
| Pilot | Mounted | 35320.25 | 61654 | 0 | 79627 |
| Additional | Text | 61839 | 61839 | 0 | 61839 |
| Additional | Mounted | 18743 | 18743 | 0 | 0 |

**At least 219222 of 356258 generated chat positions (61.5%) went to
strict rejections.** Within each row multiply calls by MeanGen and
subtract applied calls times MaxGen, flooring at zero. Even allocating
the longest pilot output in each arm to its sole application leaves a
majority across the ten calls. The additional mounted call contributed
no rejected output. This bound uses reported means as exact and excludes
setup. It measures neither recoverable work nor time. The separate lane
report flags four intervals and excludes 25 returned calls. No outcomes
are imputed. Known changed paths, repeated seeds, shared cache and template
and position differences limit generalization and attribution.

**Synthetic intervention.** Split each of 16 binary four-byte strings
after byte two and test all four binary two-byte searches. Of 64 cases,
30 have a unique source start. Separate containment finds 20/30.
Coalescing finds 30/30, recovering 10/30. Unlike the earlier gap test,
every source byte is rendered. A second scan maps rendered matches back
to consecutive source offsets and agrees on start sets. Gap, separator
and reverse-order controls yield zero gains. Stale inputs retain nulls.

The instrument assumes one pinned file and one decoded search per call.
It joins only byte-equal spans adjacent in both orders. The optional
aggregate reader requires independent attestations of closed pairing,
frozen searches and revisions, spans, rendering and cross-checks.
It checks repeated baseline fields and counts by pair and arm. Authenticity
and completeness of the supplied baseline remain external. Visibility
cannot change strict scores or establish use. No GPU trial, functional
verification, parity or release gate cleared here.

Five tests passed with `python3 -B -m unittest discover -v`.

## Teaching exercise

Split `aabb` into `aa` and `bb`. Predict whether `ab` becomes visible
if the renderer inserts another `ab` between the spans. Run
`python3 -B -m unittest test_study05.Boundary.test_false_joins -v`.
The rendered string contains the literal, but both matching bytes belong
to the separator. The source match crosses a break and stays invisible.

## Next study

How much rejected generation belongs to calls that already have a unique
visible target and fail later in strict validation? Proposed only, blocked
on verified visibility and first-failure aggregates. Freeze the closed
roster, parser and strict scores. Add a read-only stage counter after
target resolution and partition rejected generation by first failure,
keeping unknowns explicit. Compare with the undivided rejected total by
arm and pair. Predict at least half of rejected generation occurs on calls
that reached a unique visible target before failing. A smaller share with
complete coverage falsifies this. Require exact reconciliation to chat
generation and rejection counts, independent stage agreement, unchanged
strict outcomes and no stale or ambiguous target credited. Keep functional
tests separate.

## study06

# Study 06 · What survives strict validation?

## Evidence

Does at least half of rejected chat generation come from calls that
resolved a unique visible target before failing strict validation?
The closed nonpilot receipt covers 75 matched issues at one seed.
Text rejected 32 calls and mounted rejected 8. **Zero of 40 have
reported first-failure stages.** The undivided rejected token total
is also missing. The share is unknown. A share below half with complete
coverage falsifies the prediction. Keep the four repeated pilot pairs
separate. Their six rejections also lack stages.

| Arm | Applied and parsed | Reference tree | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|
| Text | 43 | 8 | 16008.37 | 65499 | 0 |
| Mounted | 67 | 12 | 12247.95 | 49150 | 0 |

As a scoring check, could even half the mounted-only parses match
the reference tree? The corresponding closed report gives these paired
counts. Both margins reconcile to the receipt.

| Outcome | Both | Text only | Mounted only | Neither |
|---|---:|---:|---:|---:|
| Parse | 41 | 2 | 26 | 6 |
| Reference tree | 7 | 1 | 5 | 62 |

**At least 21 of 26 mounted-only parses missed the reference tree.**
A match requires a parse. Even assigning all five mounted-only matches
to those 26 gives only 5/26. All five could instead belong to pairs
where both parsed, giving 0/26. Among 41 shared parses, seven shared
matches and at most six exclusive matches leave 28 to 34 where neither
matched. These are sharp bounds from allocating exclusive matches
across eligible parse groups. The actual cross-tabulation is missing.
Reproduce with
`python3 -B -c 'from study06 import overlap; print(overlap((41,2,26,6),(7,1,5,62)))'`.

The strongest counterpoint is five exclusive mounted matches against
one text match. A different tree can also be correct. This secondary
check rules out majority tree agreement in the mounted-only group.
It cannot score behavior or locate the cause of rejection. The report
excluded 53 returned calls and flagged 17 intervals. Known changed paths,
shared cache and differing positions, roles and padding limit attribution.

The read-only counter compares frozen strict results and generation
against paired rows and independent arm totals. For one raw search,
record decoding, currency, distinct full-source and visible source starts,
then strict resolution. Stop at the first failed checkpoint. A rejected
call passing all five counts as later. Missing checkpoints leave unknown
cost in the denominator and block a verdict. Independent labels must
agree. Roster completeness, revision and rendering checks, parser freeze
and independent provenance require external verification. The optional
ledger lacks this evidence. No live stage measurement, functional test,
GPU verification, parity or release gate cleared here.

Eight synthetic tests passed with `python3 -B -m unittest discover -v`.
They include a visible no-op rejection and exhaustive comparison of
bounds against all 729 three-pair assignments.

## Teaching exercise

Two pairs produce one shared parse and one mounted-only parse. Only
mounted matches a reference, once. Predict how many mounted-only parses
must match. Run `python3 -B -m unittest test_study06.Verification.test_exchange -v`.
The answer is zero. Assign the match to the shared parse. Moving it
to the other pair preserves both tables and raises the count to one.

## Next study

Do any mounted-only parses that differ from the reference fix the
reported behavior? Proposed only, blocked on a verified joint roster,
approved isolation and independent issue tests. Freeze the 26 pairs,
strict scores and original revisions. Compare each eligible mounted
edit against unchanged source and the reference edit on the same blind
regression and neighbor checks. Predict at least one behavioral recovery.
Zero recoveries with complete coverage falsifies it. Require the original
to fail the regression, the reference to pass, and the candidate to pass
both regression and neighbor checks on the pinned revision. Reject stale
inputs. Reconcile all 26 slots and retain timeouts, unavailable tests
and invalid controls as unknown. Keep this selected subset separate
from any overall arm comparison.

## Recovered Study 06 evidence

Frozen first 75 closed nonpilot pairs, 75 issues and one seed. The original per-call scores, response IDs, completion counts and source selection hashes were joined locally. A separate line scanner reproduced every recorded strict block count. No generated code ran.

| Arm | Zero strict blocks | Tokens in those calls | Other rejected | Tokens in other rejections |
|---|---:|---:|---:|---:|
| C | 32 | 520738 | 0 | 0 |
| D | 5 | 37496 | 3 | 59863 |

Of 618,097 rejected output tokens, at most 59,863 (9.69%) could have passed the required strict format stage and failed later. This conservative bound rules out the prediction of at least half under the frozen parser. It leaves the causes of the remaining rejections open. Zero strict blocks does not establish that the proposed repair itself was wrong.

The 26 mounted-only parses include 4 reference AST matches and 22 other parses. Only the latter belong to the proposed nonmatching-tree subset. Functional correctness remains unverified.

### Teaching exercise

If all three remaining rejections had failed at the last possible stage, would the prediction survive? Divide their entire output by the output of all forty rejected calls. Even the largest possible share falls below one tenth. An upper bound can disprove a hypothesis without knowing every failure cause.

### Next check

Before attributing the difference to model ability, hold the original answer bytes constant and test whether a conservative decoder can recover missing file headers unambiguously. Retain ambiguous and stale matches as failures. Report both parser scores. Never replace the original scores or infer functional correctness from formatting.

## study07

# Study 07 · Can a missing file header explain a parse gap?

## Evidence

Did any mounted-only parse with a different syntax tree fix the issue?
The recovered joint count resolves the earlier range. Four of 26 matched
the reference and are excluded. **Zero of 22 eligible edits have reported
blind behavioral checks. All 22 remain unknown.** One valid recovery
supports the prediction. Zero with complete coverage falsifies it.

The offline checker takes an independently frozen roster and bound
receipts. It requires unchanged source to fail the regression, the
reference to pass it and both controls to pass the neighbor check.
The candidate must pass both. Missing results, timeouts and invalid
controls cannot establish failure. Changed bindings reject the audit.
The historical ledger lacks the roster and independent tests. External
verification of provenance, revision currency, isolation and blindness
is required. No candidate ran.

### Observed scoring failure

On the original 75 pairs every text rejection had zero strict blocks.
Applied and parsed counts coincide, so **all 22 selected comparisons**
pit a mounted tree against a text format failure. This leaves no paired
text repair to judge in that subset. Across all pairs, text parsed 43
and mounted 67. If only zero-block calls change, with no losses, text
needs 24 of 32 rescues to tie even with mounted frozen. Allowing all
five mounted zero-block calls to recover raises this to 29 of 32.
The strongest contrary evidence is that four mounted-only parses
already matched the reference. Formatting alone cannot establish
equivalent repair quality.

The newer closed checkpoint has 84 pairs across the same count of
75 issues at one seed. Text and mounted parses rose to 49 and 76,
while tree matches stayed at 8 and 12. Thus the net gain of nine
mounted parses added zero tree matches. The gap grew from 24 to 27.
Keep repeated observations out of the frozen roster. The pilot is
separate. Sixty excluded returns and 19 flagged intervals limit inference.

| Closed arm | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|
| Text | 15352.58 | 65499 | 0 |
| Mounted | 11993.55 | 49150 | 0 |

### Synthetic intervention

Hold one edit fixed and omit just its file line. Cross zero, one or
two exact occurrences in a visible file with the same three counts in
a hidden file. Strict parsing accepted 0/9. Inferring a file only for
one visible occurrence unique across both files yielded 1/9 parses,
six ambiguous refusals, one hidden and one absent. An explicit valid
file line resolved a cross-file duplicate under both rules. This small
line grammar tests a mechanism. It cannot establish live header
frequency, parser equivalence or semantic safety. Known changed paths,
shared cache and different rendering also preclude causal attribution.
No GPU measurement or release gate is credited.

Seven tests passed with `python3 -B -m unittest discover -v`.

## Teaching exercise

A visible file contains one exact search hit. A hidden file contains
another. Predict whether deleting the explicit visible file line
preserves acceptance. Run
`python3 -B -m unittest test_study07.Header -v`.
It does not. An explicit file scopes the search. Without it, even a
unique visible hit leaves two possible targets in the pinned sources.

## Next study

Can missing file lines alone close the original 24-parse gap?
Proposal only, blocked on an authorized independent scorer with frozen
answers, complete source maps, revisions and rendered spans. Reproduce
the original strict scores across 75 pairs first. On the 32 text and
five mounted zero-block calls, insert only a missing file line for
a single complete block with one globally unique visible search hit.
Rerun the frozen parser against unchanged bytes as control and report
paired transitions separately. Reject stale, ambiguous and hidden
targets. Require all 150 baseline scores reconciled, all 37 decisions
accounted for and zero changed original successes. A net text gain
below 24 falsifies closure, otherwise require at least a tie in parses.
Missing inputs leave the comparison open. Report tree matches separately
and retain blind behavioral verification as an independent gate.

## Study 07 follow-up · Header insertion cannot close the gap

An offline replay reproduced all 150 original score records from the frozen 75-pair roster. Inputs were checked against stored answer digests, the task manifest, reconstructed base files and rendered source hashes. We left every original score intact. Among 37 zero-block calls, the alternative parser only prepended one file line to a single complete bare block when its SEARCH occurred once across the pinned candidate files and was visible in the corresponding rendered excerpt. No generated code ran.

| Arm | Strict parse | Eligible insertions | New parse total | Reference trees before → after |
|---|---:|---:|---:|---:|
| Text | 43/75 | 11 | 54/75 | 8 → 9 |
| Mounted | 67/75 | 1 | 68/75 | 12 → 12 |

All 12 eligible insertions parsed. Of the remaining 25 rejections, 13 failed marker counts, eight had extra text or a different envelope, and four lacked a unique source match. The gap shrank from 24 to 14. Header omission alone cannot explain the difference. Even allowing every text rejection with exactly one literal SEARCH marker would recover at most 23 calls, short of the required 24.

### Teaching exercise

Does a new parse mean a new verified fix? Of twelve additional parses only one matched the reference tree. Functional correctness is still unknown for both matching and nonmatching trees. Keep the permissive diagnostic separate from the original score.

### Next question

Investigate the remaining format errors by failure class without changing answers. Compare frozen output formatting against model-visible prompt boundaries and distinguish absent edits from ambiguous file targets. Preserve the question of whether any alternative repair actually fixes the issue.

## study08

# Study 08 · Which format failures must recovery reach?

## Evidence

Can envelope repair close the remaining parse gap while preserving
strict successes and refusing unresolved searches?

The recorded independent replay already reconciled 150 scores on 75
pairs. Among 32 text and five mounted zero-block calls, adding a file
line recovered 11 and one respectively. Text parses rose from 43 to 54
and mounted from 67 to 68. The net gain of ten falsified the required
24. Only one additional text tree matched, moving from eight to nine.
Mounted stayed at twelve. This is prior aggregate evidence.

The new calculation splits the remaining 21 text and four mounted
rejections across 13 marker-count failures, eight envelope failures
and four unresolved searches. Enumerating all 15 integer allocations
consistent with these margins places 9–13 marker failures and 4–8
envelope failures in text. Even if every text envelope parses and
no mounted envelope improves, **marker failures must contribute
at least six net parses** to tie. Depending on allocation the minimum
rises to ten. Each mounted envelope rescue raises the requirement by
one. Five net marker rescues falsify closure even in the best case.
The three later mounted rejections remain fixed.

The strongest counterpoint is that every previous eligible header
insertion parsed. The margins still allow a tie with broader recovery.
They reveal neither how many openings were duplicated nor whether
an edit was intended. Marker counts alone cannot distinguish missing
edits from repeated delimiters.

In a synthetic line grammar, removing one of two adjacent opening
lines only when the rendered prompt ended with that line recovered
one parse in one trial versus zero with the same answer and a neutral
prompt ending. Both unchanged controls failed. Hidden, stale,
ambiguous, absent and syntactically invalid targets stayed rejected.
An exact boundary match does not prove copying. No live prompt joins
were available here. This diagnostic never changes strict scores.

The separate cumulative checkpoint covers 107 closed nonpilot pairs
across 77 issues at one seed. Text and mounted parsed 64 and 98,
with 11 and 15 matching trees. MeanGen was 13507.24 and 11077.57,
MaxGen 65499 and 49150, with zero cutoffs each. Do not pool this
checkpoint with the original cohort. Known paths, repeated issues,
shared cache, rendering differences, 64 excluded returns and 20
flagged intervals limit inference. Blind behavior, runtime parity,
GPU validation and release remain open.

Validate with `python3 -B study08.py` and
`python3 -B -m unittest discover -v`. Five tests passed.

## Teaching exercise

A prompt ends with a search delimiter. The answer starts with two
copies followed by one complete visible edit. Predict what happens
if only the prompt ending changes to ordinary prose. Run
`python3 -B -m unittest test_study08.Boundary.test_prompt_swap -v`.
The diagnostic loses its parse because the repeated line no longer
matches the boundary. The unchanged answer fails in both controls.

## Next study

Could adjacent duplicate openings supply even the six net parses
needed under ideal envelope recovery? Proposal only, blocked on an
authorized independent scorer with frozen renderings and revisions.
Reconcile the header replay and classify all 13 marker failures by
arm and opening count, separating absent, single, adjacent double
and other multiple openings. Compare unchanged answers with removal
of one adjacent leading duplicate matching the final prompt line.
Use a neutral prompt ending as a negative control. Require one
complete block, unique visible current source and unchanged original
successes. Report paired parse transitions and tree changes separately.
Fewer than six net rescues falsifies sufficiency even with ideal
envelopes. Accept feasibility only if net rescues plus the observed
text envelope count reach 14 with complete accounting and zero
negative-control rescues. Actual closure requires a measured tie or
better. Blind functional checks remain independent.

## Direct file editing research direction

[Experiment plan](direct_edits/PLAN.md). Keep canonical file bytes as the reference. Test direct KV updates against full prefill and checkpoint replay. A correct follow-up edit and safe invalidation after an early change are the first gates. Training remains a separate proposed experiment.

## study09

# Study 09 · When should a parsed edit be reconsidered?

## Evidence

Can a mounted-first policy recover every available reference tree by
consulting text only when mounted parsing fails? **No. It necessarily
misses one to three matches.** This is a bound on selection among
existing outputs. No retries were run.

The closed nonpilot report covers 121 pairs across 79 issues at one
seed. The paired counts reconcile with the cumulative receipt.

| Observed outcome | Both | Text only | Mounted only | Neither |
|---|---:|---:|---:|---:|
| Strict parse | 69 | 2 | 42 | 8 |
| Reference tree | 11 | 3 | 8 | 99 |

Mounted alone matches 19 trees. Three more pairs match only in text,
but only two pairs lack a mounted parse while having a text parse.
Even assigning both to text matches leaves at least one lost match
among the 69 shared parses. Enumerating all compatible allocations
gives 19–21 matches for mounted first versus 14–22 for text first.
Either policy selects 113 parses. The comparator with perfect knowledge
of reference agreement gets 22 matches. Reaching 22 would falsify the
mounted-first bound and require checking the margins or policy.

The strongest counterpoint is that mounted alone beats text by five
matches and text first could lose eight mounted matches. Reversal
offers no guarantee. A different tree could still solve the issue.
Known paths, differing rendering, shared cache, repeated issues,
69 excluded returns and 22 flagged intervals limit interpretation.

| Arm | MeanGen | MaxGen | Cutoffs | Fresh including setup |
|---|---:|---:|---:|---:|
| Text | 13288.74 | 65499 | 0 | 808016 |
| Mounted | 10630.60 | 49150 | 0 | 805284 |

Mounted includes 756601 setup positions. Conditional retry costs and
per-reader setup are unknown. No behavioral, runtime or release gate
cleared.

### Prior recovery proposal

The separate 75-pair header replay still lacks an independent opening
breakdown and neutral swap. The optional REPLAY_LEDGER checker requires
aggregate attestations and reconciles both arms against study08.
Baseline columns are calls, strict parses and trees, header insertions,
post-header parses and trees, and later failures. Each opening class
reports calls, rescues, rescued tree matches and neutral rescues.
Leading double means exactly two adjacent initial openings. Only one
matching boundary line may be removed. The scorer must independently
verify frozen inputs, one complete block, unique visible current source
and unchanged scores elsewhere. Counts cannot prove those attestations.

Across 13 marker failures, fewer than six net rescues falsifies
sufficiency even granting eight text envelopes. Feasibility needs net
plus observed text envelopes at least 14 and zero neutral rescues.
Actual closure requires a measured tie or better. Marker removal alone
cannot supply 14. The combined intervention remains unmeasured.
Synthetic controls exercise these rules without scoring private answers.

Run `python3 -B study09.py` and `python3 -B -m unittest discover -v`.
Five tests passed, including all 729 synthetic three-pair assignments.

## Teaching exercise

Both edits parse on one pair. Only text matches. Predict how many
matches a mounted-first parse fallback loses. Run
`python3 -B -m unittest test_study09.Recovery.test_conflict -v`.
It loses one because a successful mounted parse suppresses reconsideration.

## Next study

Can a cheap edit-size rule recover the missed trees without losing
mounted matches? Proposal only, blocked on independently verified
aggregate comparisons for the frozen 121 pairs. On the 69 shared
parses choose text only when it changes fewer source lines, counting
additions plus deletions under one frozen diff algorithm. Keep mounted
on ties and use the sole parse elsewhere. Compare against mounted-first
fallback on identical candidates. Require all pairs accounted for,
unchanged sole selections, at least one new tree match and zero lost
matches. Any loss or no gain falsifies the rule. Report switches and
paired gains and losses separately. Missing evidence leaves it open.
Require held-out replication and independent blind tests before any
claim about repair quality.

## study10

# Study 10 · Choosing between strict edits

## Evidence

Can fewer changed lines recover a reference tree without losing any
mounted-first matches? **Open.** Study 09 established missed matches,
but the frozen 121 pairs lack an independently verified table linking
line counts to tree outcomes. The available replay ledger covers a
different task. Neither later checkpoint supplies the missing comparison.

The new instrument compares complete file maps against the same base.
Use byte lines with endings retained, per path, base first, Python
SequenceMatcher with automatic junk detection off. Count deletions plus
additions, including both sides of replacements. On 69 shared parses
switch only for strictly smaller text edits. Preserve two text-only and
42 mounted-only choices and eight abstentions. Compare with mounted
first on identical candidates. Any loss or zero gains falsifies the rule.

For an optional REPLAY_LEDGER export, use the fixture schema. Each row
counts both trees matching, text alone, mounted alone and neither.
Rows split shared parses by text size relative to mounted, then record
sole parses and abstentions. The checker reconciles both frozen margins
and reports switches, gains and losses separately. Independent scoring,
pair identity and unchanged selections require external verification.
Synthetic results exercise the gate only. Live switches, gains and
losses are unknown.

### Does excluding failed parses preserve the ranking?

**No.** In the closed nonpilot receipt across 129 pairs, 80 issues and
one seed, mounted leads by five reference trees. Restricting each arm
to its own strict parses drops 52 text failures and ten mounted failures.
Text then leads by 3.13 percentage points on unequal subsets.

| Arm | All attempts | Own parses | Fresh including setup | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Text | 16/129 | 16/77 | 929351 | 13633.05 | 65499 | 0 |
| Mounted | 21/129 | 21/119 | 926473 | 10964.69 | 49150 | 0 |

Mounted includes 873153 extraction positions. In a sensitivity calculation
only, give each failure denominator weight w and each parse weight one.
Solving 16/(77+52w) = 21/(119+10w) gives 287/932, about 0.308.
Above that weight mounted leads. Keep all attempts at full weight for
the primary comparison. This calculation changes no candidate.

A separate, overlapping 130-pair report checks whether pooling source
budgets alone explains reversal. It excludes 75 other calls and flags
24 intervals. Do not combine snapshots.

| Budget | Pairs | Text trees/parses | Mounted trees/parses | Text MeanGen / MaxGen | Mounted MeanGen / MaxGen | Cutoffs both |
|---|---:|---:|---:|---:|---:|---:|
| 16000 | 65 | 7/37 | 11/57 | 14737.43 / 65499 | 10188.08 / 41999 | 0 |
| 48000 | 58 | 7/36 | 8/56 | 11783.29 / 63678 | 11361.81 / 49150 | 0 |
| Full | 7 | 2/4 | 2/7 | 16881 / 49561 | 13587.14 / 42698 | 0 |

At 48000, text trails 7 to 8 across 58 attempts yet leads among own
parses. The strongest counterexample is 16000, where mounted leads
under both denominators. Full coverage ties on attempts. These margins
cannot establish superiority on the same shared parses. Known paths,
repeated issues, shared cache and differing rendering limit attribution.
Tree agreement leaves functional correctness unknown. Held-out replication,
independent blind tests, runtime parity and release gates remain open.

Validate with `python3 -B study10.py` and `python3 -B -m unittest discover -v`.
Seven synthetic tests passed.

## Teaching exercise

In six paired attempts text matches once in two parses and mounted
twice in six parses. Predict the winner when each failed parse counts
as half an attempt. Run
`python3 -B -m unittest test_study10.Study.test_reversal -v`.
Mounted wins 2/6 against 1/4. Text leads only below quarter weight,
because omitting its four failures shrinks its denominator.

## Next study

Does the apparent text advantage at 48000 survive matching both the
parse cohort and issue weights? Proposal only, blocked on independent
aggregate scoring of the frozen 58 pairs. Compare the observed own-parse
control with a paired tree difference restricted to shared parses, then
average within issue before weighting issues equally. Keep sole failures
and double failures in a separate reconciliation to the full 58 and
report issues omitted from the shared comparison. Require the original
36 and 56 parses and seven and eight tree hits, complete accounting and
positive text differences under both paired summaries. A tie or reversal
in either falsifies persistence. Missing joins leave it open. Retain
all-attempt scoring for decisions.

## Study 10 follow-up · Smaller edits and shared parses

The first 121 closed pairs were replayed locally from frozen candidate edits. Both arms matched the rendered source digest for each issue. A second edit reader reconstructed the strictly parseable outputs against the base files. The recorded classification rule ran before rescoring, and all frozen strict scores reproduced. No generated code ran.

| Text edit size relative to mounted | Both match | Text alone | Mounted alone | Neither |
|---|---:|---:|---:|---:|
| Smaller | 1 | 0 | 0 | 24 |
| Equal | 7 | 3 | 1 | 15 |
| Larger | 3 | 0 | 0 | 15 |
| Only text parsed | 0 | 0 | 0 | 2 |
| Only mounted parsed | 0 | 0 | 7 | 35 |
| Neither parsed | 0 | 0 | 0 | 8 |

Preferring a smaller text edit switched 25 choices. Zero gains and zero losses left reference-tree agreement at 19/121. The preregistered improvement criterion failed. The four shared-parse disagreements all occurred on equal-sized edits.

### Does text lead after matching the 48k-character cohort?

For the 58 distinct issues in the 48k-character window, text scored 7/36 among its own parses and mounted scored 8/56. Exactly 36 issues parsed in both arms. Among those 36, five matched both reference trees, two matched only text and 29 matched neither. That gives text a 2/36 lead on shared parses. Equal issue weighting gives the same difference because each issue occurs once. Among the remaining 22, twenty parsed only on mounted input and three of those matched the reference. Two failed to parse in both arms.

### Teaching exercise

Which method wins if an unparsable edit counts as a miss? Add the three sole mounted matches to the five shared ones. Mounted leads 8/58 to 7/58 across the full cohort. Conditioning on a successful parse answers a different question from whether the method produced a reference-equivalent result at all. Neither establishes functional correctness.

### Next decision

Do not use edit size alone to select a repair. Blind regression checks on the four equal-size disagreements would discriminate candidates. Until then, report their behavioral outcomes as unknown.

## study11

# Study 11 · What does an equal-size switch risk?

## Evidence

Does the text lead at 48000 survive matching parses and weighting each
issue equally? The prior independent follow-up already answered yes.
Rechecking its aggregate gives 7/36 versus 8/56 on each arm's own
parses, a text lead of 13/252. On 36 shared parses, five match both
ways, two only for text and 29 neither. Both paired and equal-issue
differences are positive at 2/36 because each issue occurs once.
A tie or reversal on either would falsify persistence. Of 58 issues,
22 drop out, including 20 mounted-only parses with three matches and
two double failures. No text-only parses occurred. **Mounted wins
8/58 to 7/58 on all attempts**, the decision denominator. The check
relies on published distinctness and joins. Missing joins leave it open.

Can we recover missed trees without sacrificing any mounted-first hit?
In a separate post hoc simulation on the frozen 121 pairs, choose text
only when both strict parses have equal changed-line counts, otherwise
keep mounted first with sole-parse fallback. Use the prior byte-line
metric. The earlier smaller-only rule gained and lost zero.

| Equal-size choices | Both trees match | Text alone | Mounted alone | Neither |
|---|---:|---:|---:|---:|
| 26 of 69 shared parses | 7 | 3 | 1 | 15 |

Switching all 26 raises agreement from 19/121 to 21/121. **One loss
rejects the rule** despite three gains. The other 43 shared choices,
two text-only parses, 42 mounted-only parses and eight abstentions
stay fixed. Reviewing only the four discordant scores would leave
22 switches unchecked, including 15 where both trees miss. Equal
scores do not establish equal behavior or even different edits.

The latest closed nonpilot receipt is an overlapping snapshot, with
149 pairs across 81 issues and one seed. It lacks the size breakdown
needed to replicate this comparison. Keep the snapshots separate.

| Arm | Parses | Trees | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|
| Text | 87 | 18 | 13237.41 | 65499 | 0 |
| Mounted | 139 | 25 | 10739.33 | 49150 | 0 |

Known paths, shared cache, repeated issues and rendering differences
limit attribution. The replay ledger lacks blind scores. The optional
REPLAY_LEDGER checker uses the synthetic fixture schema, with tree
rows and behavioral columns in the table's outcome order. Independent
verification of membership, controls and isolation remains external.
No candidate ran here. Functional quality, runtime parity, held-out
replication and release remain open.

Validate with `python3 -B study11.py` and
`python3 -B -m unittest discover -v`. Seven synthetic tests passed.

## Teaching exercise

Suppose three switches newly pass blind tests. A fourth preserves a
pass. Predict whether the rule survives if one of the 15 double tree
misses passes only under mounted input and all other outcomes tie.
Run `python3 -B -m unittest test_study11.Study.test_hidden_loss -v`.
It fails the no-loss gate. The net gain of two hides a regression
outside the four tree disagreements.

## Next study

Can a blind regression screen preserve the mounted success while
recovering a text success among equal-size choices? Proposal only,
blocked on independently verified isolated scoring of all 26 pairs.
Freeze two disjoint suites before seeing arm labels. Require the base
to fail and the reference to pass each suite. Switch from mounted to
text only when text alone passes the first suite. Compare with mounted
first on the untouched second suite across all 26, stratifying losses
by tree agreement after selection. Accept only with complete controls,
at least one new second-suite pass and zero lost passes. Any loss or
zero gains falsifies the screen. Missing tests leave it open. Retain
the other 95 decisions and require independent replication before use.

## Counter discrepancies concentrate in long generations

A retrospective audit through the first stop after 03:30 Eastern covered 173 nonempty complete intervals with no remaining open pairs and no recorded worker failure. Each had matching counts of admitted and completed requests. The audit excluded unclosed attempts, resource failures and the pilot. Of these intervals, 149 balanced and 24 had unexplained token deltas. The latter contain 58 of 356 returned calls and 2,381,147 of 5,953,681 chat generation positions. Excluding them preferentially removes long responses.

### Candidate mechanism

The local Helios source at 1dfc0a205107c99a5580af1d5638624d87a6d008 contains paths that park and resume a sequence after a loop intervention or a reasoning budget boundary. An internally resumed prefix can contribute additional work even when the user sees one completed answer. The observations below are consistent with this mechanism. The experiment did not record an independent request-level resume event.

- Fourteen anomalous windows contained 16 answers missing the usual loop metadata. Eleven were text, five mounted. Each reported internal reasoning count minus 15 matched an available trigger count in the server log, respecting multiplicity. Counts alone do not prove identity.
- Eleven anomalous windows included a response with loop metadata and at least 65,536 generated positions. One window had both signals.
- Diagnostic rule fitted to these records only. For a missing-metadata answer, predict extra input equal to logical prompt plus reported reasoning positions plus two. For a long response with metadata, predict logical prompt plus 65,537. Sum by window. It reconstructs the extra logical input exactly in 22 of 24 windows and within one position in the other two. No signal occurred in the 149 balanced windows.
- The rule does not reconcile extra generated positions. All 24 windows remain excluded from the verified comparison. It is unsafe to promote a result just because a derived rule fits it.

### Teaching exercise

If 58 of 356 calls are excluded, how much generation is omitted? The answer is about 40%, despite only 16% of calls being omitted. State both denominators. Report costs over all attempts separately from a comparison conditional on exact reconciliation.

### Next study

Freeze this rule and evaluate future disjoint intervals. Record an explicit resume ID, original request ID, carried length, extra fresh and reused positions, injected tokens and discarded speculative positions before assigning any residual to a mechanism. Keep the same safety and release gates. Distinguish a correct answer from a fully attributed computation.

## study12

# Study 12 · What can a second candidate buy?

## Evidence

Could generating both candidates match mounted alone on fresh input
positions per reference tree, even with free perfect selection?
**No under the recorded charges.** The closed nonpilot receipt covers
157 matched pairs across 83 issues and one seed. The paired report
counts 14 matches in both arms, four in text alone, 12 in mounted
alone and 127 in neither. These totals reproduce both arm margins.

| Arm | Strict parses | Tree matches | Fresh chat | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Text | 89 | 18 | 1266923 | 13603.10 | 65499 | 0 |
| Mounted | 146 | 26 | 65815 | 11737.72 | 56990 | 0 |

Mounted setup adds 1197469 positions. Mounted alone costs 1263284
divided by 26, about 48588 per match. The strongest contrary evidence
is four recoverable misses. Even granting all four without a loss,
the simulated best choice costs 2530207 divided by 30, about 84340.
Parity requires at least 53 matches at that cost. Equivalently the
four gains buy at most 194351 extra fresh positions. This rejects
the cost case for always generating both under this proxy. It says
nothing about the marginal cost of selecting already saved edits.

Shared cache means removing calls could change charges. Known paths,
different rendering, repeated issues, 80 excluded returns and 26
flagged intervals limit inference. Generation, test costs and latency
are outside this calculation. Different trees can solve the issue.

The earlier 26 equal-size choices among 121 pairs remain a separate
frozen comparison. The single-suite table cannot identify whether
first-suite switches gain or lose on a second suite. The new checker
uses joint counts indexed by tree, screen and holdout outcome. Each
axis orders both passes, text only, mounted only, neither. Only the
text-only screen row switches. All 26 contribute to held-out totals.
A loss in any tree group or zero gains rejects the rule. The other
95 must remain fixed. Missing controls leave the question open.

No isolated scores were available. The optional REPLAY_LEDGER input
follows the synthetic example. Independent review must establish
membership, isolation, suite separation and timing before attesting
them. Aggregate checks cannot establish these facts. No candidate ran.
Behavior, independent replication, runtime parity and release remain open.

Validate with `python3 -B study12.py` and
`python3 -B -m unittest discover -v`. Six synthetic tests passed.

## Teaching exercise

Among 15 double tree misses, one pair favors text on the screen.
On holdout one favors text, one mounted and 13 neither. All other
pairs fail both ways. Predict whether those totals determine the gain.
Run `python3 -B -m unittest test_study12.Study.test_same_margins -v`.
They do not. Switching the text winner raises one pass to two.
Switching the mounted winner drops one to zero. Both assignments
preserve every separate suite total within the tree group.

## Next study

Can a failing mounted regression test target text retries cheaply
enough to preserve verified quality? Proposal only, blocked on frozen
disjoint suites, isolated scoring and attributable retry costs. On
new paired issues, request text only after a strict mounted rejection
or first-suite failure. Switch only to a strict first-suite text pass.
Compare with mounted alone under matched starting cache conditions.
Charge all setup, retries and following reads. Require base failure
and reference success on both suites and score every decision on
untouched holdout tests. Accept only with at least one new pass, no
lost passes and no increase in fresh positions per verified pass.
Any violated threshold falsifies the proposal. Missing controls,
unreconciled costs or a zero baseline denominator leave it open.
Require independent replication before use.

## study13

# Study 13 · Can a regression screen afford text retries?

## Evidence

The behavioral comparison with mounted alone remains **open**. The
closed nonpilot sample has 161 matched pairs across 83 issues at one
seed. No isolated suite scores or conditional charges were supplied.

| Observed arm | Strict parses | Tree matches | Fresh chat | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Text | 90 | 18 | 1274033 | 13673.48 | 65499 | 0 |
| Mounted | 150 | 26 | 67142 | 11834.91 | 56990 | 0 |

Both match on 14 pairs, text alone on four, mounted alone on 12
and neither on 131. Mounted setup adds 1203169 positions. In the
full-source subgroup mounted parses all 22 but matches only six.
Text uses 414249 fresh positions there.

**Simulation.** Suppose a screen detects every mounted tree miss and
only those misses. Retry 135 times and grant all four extra matches
without losses. At the mounted rate of 1270311 positions per 26
matches, the total incremental allowance is 195432 positions.
Even making every other retry and all following reads free, equal
charges within full source cost 414249 times 16/22, or 301272.
This falsifies parity under that allocation.

The strongest counterexample would concentrate at least 218817
positions on the six skipped full-source calls. The totals permit
that allocation. Shared cache could also change charges on replay.
No such concentration was measured. Tree agreement cannot establish
behavior. Known paths, rendering differences, repeated issues, 85
excluded returns and 29 flagged intervals limit inference.

**Instrument.** The synthetic fixture defines the optional REPLAY_LEDGER
aggregate. For each frozen suite report completed base runs, base passes,
completed reference runs and reference passes. Require every base to
fail and every reference to pass. Group decisions by count, mounted and
text screen states, actual switch, mounted holdout pass and selected
holdout pass. Reject means no strict candidate and scores as failure.
Fail means strict but failed the first suite. Retry once on either,
switch only on a strict text pass and retain every decision.

Each lane records setup, mounted calls, retries and following reads
with logical input equal to fresh plus reused and an independent fresh
counter. The fixture assumes at least one setup and following call per
issue. Include all associated work. Independent reviewers must attest
pairing, isolation, complete attribution and selection before unblinding.
Counts cannot prove these conditions. Missing controls, contradictory
receipts or zero mounted passes leave the test open. Otherwise any
lost pass, zero gains or higher fresh positions per holdout pass
falsifies the rule. Independent replication is required before use.
Latency, generation costs, runtime parity and release remain unverified.

Run `python3 -B study13.py` and `python3 -B -m unittest discover -v`.
Seven synthetic and arithmetic checks passed.

## Teaching exercise

Mounted spends 12 for two passes. Three retries add six and one
switch gains a pass. Predict what happens if the next reader costs
one extra position. Run
`python3 -B -m unittest test_study13.Retry.test_boundary -v`.
Initially both spend six per pass. The extra read raises the policy
to 19/3 and falsifies parity despite the gain.

## Next study

Do skipped full-source calls actually carry enough fresh work to
reverse the equal-charge result? Proposal only, blocked on an
independently reconciled aggregate joining text fresh charges to
mounted tree outcomes within each source budget for these 161 pairs.
Mask text charges on mounted matches in fixed history. Compare with
uniform charges within budget and mounted alone. Require the six
skipped full-source calls to cover at least 218817 positions and all
135 retained calls together to cost at most 195432. Either breach
falsifies affordability even with four free perfect selections.
Accept only fixed-history feasibility if both hold and all margins
reconcile. Missing joins leave it open. Actual conditional cache costs
and blind behavioral replication remain separate gates.

## study14

# Study 14 · How concentrated must retry savings be?

## Evidence

Can skipping text on mounted reference tree matches buy four extra
matches at the mounted rate? **Open for the frozen 161 pairs.** The
83 issues at one seed have 14 joint matches, four text only, 12 mounted
only and 131 joint misses. Mounted costs 1270311 fresh positions including
setup for 26 matches. Even perfect selection allows only 195432 extra
positions for 135 retries. The six skipped full-source calls must absorb
at least 218817 of 414249. Equal charges leave 301272 on the other 16
before any smaller budgets. The outcome and charge join is missing.

The instrument reads an optional REPLAY_LEDGER. The synthetic fixture
shows the schema. Supply independently counted margins by source budget
in the column order documented above LATEST. Joined rows count both,
text only, mounted only and neither, then sum text fresh positions on
mounted hits and misses respectively. Attest the frozen pairs occur
once, margins were independently reconciled and history is unchanged.
Aggregates cannot prove those attestations. Inconsistent evidence stays
open. Either threshold breach falsifies affordability. Meeting both
supports only fixed-history feasibility.

**New observation.** In the later closed nonpilot sample of 176 pairs
across 86 issues at one seed, both arms match on 16, text alone on four,
mounted alone on 12 and neither on 144. Mounted parses all 22 full-source
attempts yet misses 16 trees. Across budgets the following totals include
all failures. Mounted setup adds 1223408.

| Arm | Strict parses | Matches | Fresh chat | MeanGen | MaxGen | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Text | 95 | 20 | 1301090 | 13886.55 | 65499 | 0 |
| Mounted | 162 | 28 | 73594 | 12183.72 | 56990 | 0 |

**Derived bound for this later sample only.** Four gains at 1297002/28
buy 185286 positions. Uniform text charges within each budget would
cost about 1059974 for 148 retries. Even with arbitrary concentration,
at least one skipped call must cost 56603 or more. For a proposed peak,
subtract peak times mounted hits from each budget's text total, floor
each remainder at zero and sum. At 56602 the 48000 and full groups
alone leave 110660 and 74637, exceeding the allowance by 11.

The strongest counterexample is that 56603 permits a remainder of
185283 if the smaller groups hide all their cost on hits. No peak was
observed in the supplied totals. This optimistic allocation assumes
nonnegative charges and free perfect decisions. Shared cache, repeated
issues, known paths, different rendering, 87 excluded returns and 30
flagged intervals limit interpretation. Tree agreement leaves behavior
unknown. Conditional costs, generation expense, following reads, blind
replication and release gates remain open.

Run `python3 -B study14.py` and `python3 -B -m unittest discover -v`.
Six arithmetic and synthetic checks passed.

## Teaching exercise

Suppose the skipped full-source calls cover exactly 218817. That leaves
414249 minus 218817, or 195432. Predict whether one retained position
elsewhere matters. Run
`python3 -B -m unittest test_study14.Audit.test_other_budget -v`.
It breaks parity because the full-source retries already spend the
entire allowance.

## Next study

Can any choice of 28 skips with the observed budget counts afford
the 148 retries on the frozen 176 pairs? Proposal only, blocked on
independently reconciled text charge order statistics. Ignore outcomes
and grant the policy the most expensive 3, 11, 8 and 6 calls in ascending
budget order, full last. Compare the remaining charge with uniform
skipping and mounted alone. Reject even this optimistic allocation if
the skipped sum is below 1115804. Accept only arithmetic possibility
if all group counts and sums reconcile and the threshold is met.
A single large call could clear the peak bound while the rest save
too little. This test needs no outcome join and cannot establish
actual selection, conditional savings or behavioral quality.

## Study 14 follow-up · Is a text retry worth its input cost?

**The proposed blanket retry loses under the observed charges.** In the frozen 161-pair study, mounted alone spent 1,270,311 fresh positions for 26 reference tree matches. A perfect oracle skipping text when mounted already matched still spends another 1,029,804 positions to recover four matches. Its break-even allowance was only 195,432.

### Most favorable possible allocation

Replayed the 176-pair follow-up using the original request usage, paired evidence hashes and reconciled setup totals. Each matched pair occurs once. Give a hypothetical chooser the most expensive skips in each source budget, ignoring whether the skipped call was useful.

| Source characters | Calls | Skips | Text charge | Saved on actual mounted matches | Largest possible saving |
|---|---:|---:|---:|---:|---:|
| 6,000 | 31 | 3 | 59,412 | 3,842 | 8,934 |
| 16,000 | 65 | 11 | 263,953 | 42,294 | 58,004 |
| 48,000 | 58 | 8 | 563,476 | 80,951 | 120,379 |
| Full | 22 | 6 | 414,249 | 118,917 | 155,585 |

Even those ideal skips save just 342,902 of 1,301,090 fresh text positions. The remaining 958,188 exceed the allowance of 185,286. The actual outcome-conditioned remainder was 1,055,086. The calculation assumes the observed cost of each call holds under a different retry schedule. This is a retrospective bound under fixed charges, not a measured sequential retry.

### Teaching exercise

What if we retry only when the mounted patch fails to parse? That rule requires no knowledge of the reference. It selects 14 calls at a cost of 53,408 fresh positions, with **zero** new reference matches. All four recoverable text-only tree matches occur when mounted produced a parseable edit. A parser cannot distinguish all wrong edits from correct ones.

### Next decision

Keep parse failures visible. Look for an independent correctness signal that can reject a syntactically valid wrong change before paying for another generation. Compare a cheap verifier against random selection on a new held-out cohort, counting verification costs and false rejections. No functional outcome has been established by this calculation.

## study15

# Study 15 · Can source budget target a second edit?

## Evidence

**Fourteen of 15 budget choices are too expensive even with perfect
selection.** The remaining choice needs two gains from 27 retries.
Whether it supplies both is unknown.

The preregistered question was already answered in the study 14 follow-up.
I checked its published top sums against the frozen counts and charges
for 176 closed nonpilot pairs across 86 issues at one seed. Skipping
the most expensive 3, 11, 8 and 6 text calls saves 8934, 58004, 120379
and 155585 fresh positions respectively. The sum of 342902 falls below
the required 1115804. The 148 remaining calls cost 958188 versus
1059974 expected under uniform skipping within budgets. Even granting
all four text-only reference tree matches, cost per match rises from
1297002 / 28 = 46321.5 mounted alone including setup to
2255190 / 32 = 70474.69. The aggregate check relies on the prior
independent ordering audit.

**New test.** The observed 14 mounted parse failures account for
53408 text positions and zero recoverable matches. All four gains
lie among 162 mounted parses. Can a rule retrying every mounted parse
in any nonempty subset of source budgets afford the gains? Keep all
176 original mounted calls and grant a free chooser that never loses
a match. Reject if the minimum extra cost exceeds 46321.5 times the
maximum possible gains.

| Source budget | Retries | Fresh cost lower bound | Gains needed |
|---|---:|---:|---:|
| 6000 | 27 | 47500 | 2 |
| 16000 | 57 | 217391 | 5 |
| 48000 | 56 | 510068 | 12 |
| Full | 22 | 414249 | 9 |

For each subset subtract at most 53408 once from total text cost.
Also bound omitted calls by the published largest sums in each group.
Use the stronger floor. Every subset containing a larger budget already
exceeds the four-gain limit of 185286.

**Strongest counterexample.** Both small-budget text matches could
be exclusive. Even the entire group costs only 59412, below the
two-gain allowance of 92643. One shared match kills that possibility.
The later cumulative receipt has 186 pairs, 99 text and 171 mounted
parses, and 20 and 31 matches respectively. It cannot resolve this
earlier overlap. MeanGen / MaxGen / Cutoffs for text and mounted were
13886.55 / 65499 / 0 and 12183.72 / 56990 / 0 on the frozen sample,
13812.02 / 65499 / 0 and 12370.81 / 58347 / 0 on the later receipt.

These are retrospective bounds under fixed charges. Shared cache,
repeated issues, known changed paths, differing templates and excluded
returns limit inference. Generation, verification and following reads
remain unpriced. No sequential policy ran. Tree agreement cannot verify
behavior. Blind replication, runtime parity and release gates remain open.

Validate with `python3 -B study15.py` and
`python3 -B -m unittest discover -v`. Seven checks passed.

## Teaching exercise

The three largest charges sum to 8934. The fourth cannot exceed
8934 / 3 = 2978. Predict whether skipping four calls could leave
only 46321 positions out of 59412. Run
`python3 -B -m unittest test_study15.Audit.test_survivor -v`.
No. At most 11912 disappear, leaving at least 47500. One gain
cannot pay for the retries.

## Next study

Can the smallest budget supply both required gains? Proposal only,
blocked on a reconciled aggregate overlap. Freeze the same 176 pairs.
Simulate requesting text only on the 27 mounted parses at 6000 and
retaining the better tree by oracle, against mounted alone. Independently
cross-tabulate reference matches on those parses. The optional
REPLAY_LEDGER object records parsed_6000 in order both, text only,
mounted only, neither. Require frozen_176_once, independent_join and
same_history all true after independent review. These attestations
cannot be proven from totals. Require 27 pairs, two text matches and
three mounted matches. Missing or inconsistent evidence stays open.
Any shared match falsifies affordability. Accept only fixed-charge
oracle feasibility if both text matches are exclusive. Even then a
blind selector would need to recover both without losing a mounted
match before any practical claim.

## Study 15 follow-up · No source-budget retry wins

Rejoined the same 176 accepted pairs using the original response usage and strict scores. Each row below considers text retries only when the mounted candidate parses. Grant a free chooser that never loses an existing reference match. A gain requires a text-only reference match.

| Source characters | Eligible retries | Both match | Only text | Only mounted | Neither | Text fresh positions |
|---|---:|---:|---:|---:|---:|---:|
| 6,000 | 27 | 2 | 0 | 1 | 24 | 52,082 |
| 16,000 | 57 | 6 | 1 | 5 | 45 | 228,883 |
| 48,000 | 56 | 5 | 2 | 3 | 46 | 552,468 |
| Full | 22 | 3 | 1 | 3 | 15 | 414,249 |

The smallest budget supplies **zero** of the two required gains. Both text matches were already mounted matches. Every other row costs more than the mounted average of 46,321.5 fresh positions per new reference match. Because the incremental excesses add over disjoint budgets, all 15 nonempty combinations lose under these fixed charges. Adding back the 14 excluded parse failures reconciles 53,408 further text positions, making 1,301,090 overall. The costs would need remeasurement under another schedule.

### Teaching exercise

Would two correct text candidates justify paying 52,082 positions? Only if they add value beyond the existing candidate. Check the overlap before counting gains. Here both answers duplicate the same reference successes.

### New direction

The fixed budget question is closed for this roster. Move from retry arithmetic to the [direct edit protocol](../direct_edits/PLAN.md). A small independent synthetic fixture can test a stale parent, a token-boundary change, a dependent reader and an unaffected neighbor. Measure how much evidence must be invalidated before treating local replacement as correct. Keep CPU fixtures separate from live GPU state evidence and release evaluation.

## study16

# Study 16 · How far must an edit propagate?

## Evidence

**Observed.** The study 15 follow-up already answered the retry question.
Among 27 mounted parses at 6000 characters in the frozen 176 pairs,
the published join reports 2 shared reference matches, 0 text only,
1 mounted only and 24 neither. Against mounted alone even perfect
selection adds zero matches for 52082 fresh positions. One shared
match suffices to falsify the required two gains. The optional ledger
lacks the join. Its independent gate remains open. Totals cannot attest
provenance.

The newer closed sample spans 189 pairs across 88 issues at one seed.
Text applied strictly and parsed on 100, mounted on 172. Only 20 and
31 respectively matched the reference tree. MeanGen / MaxGen / Cutoffs
were 13744.94 / 65499 / 0 and 12249.69 / 58347 / 0. Known changed paths,
shared cache, differing rendering and excluded returns limit inference.
These counts motivate checking the reader after an edit. They cannot
diagnose stale state or establish behavioral correctness.

**New CPU simulation.** Can replay from the first changed token preserve
the full rebuild result while reusing a prefix? A setting feeds a caller
that doubles it. A third value is independent. Each state records its
entire token prefix. Digits form runs and other bytes stand alone.
Insertion, substitution, deletion, no-op and revert gave 5/5 exact
agreements with rebuilding, including the caller and neighbor. Any
difference in state or expected answer falsifies correctness. A stale
write after revert was rejected despite identical source bytes.

Granting an oracle replacement of just the numeric state left incorrect
suffixes on 4/5 operations. Keeping the old caller separately gave 4/5
wrong answers. The no-op needed no replay in either arm. Across four
changes replay constructed 20 source states versus 40 for rebuilding.
Both refresh the caller on each change. This counts logical states only.
Full retokenization, history copying and reader work preclude inferring
a time saving.

**Strongest counterexample.** Adding a leading zero changes history
while preserving the doubled answer. A behavioral check alone would
miss stale evidence. Conversely the synthetic history forces suffix
divergence by construction. Both arms share tokenizer and state code.
Real cache equivalence, concurrent publication, recovery, GPU performance,
functional repairs and release gates remain unverified.

Validate with `python3 -B study16.py` and
`python3 -B -m unittest discover -v`. Seven tests passed.

## Teaching exercise

Insert 2 after the digit in `rate=1;end`. The reader now returns 24
instead of 2. Predict whether the six bytes before the insertion
preserve six states. Run
`python3 -B -m unittest test_study16.Replay.test_boundary -v`.
Only five survive. The old digit joins the new digit into one token.
That token and the four suffix states must be rebuilt.

## Next study

Can a reader safely make a second edit after publication is interrupted?
Proposal only, blocked on a synthetic durable store. Use this replay
sequence with a staged revision and a single committed root. Interrupt
after each byte, state and root publication phase, then reopen and write
the doubled value through the caller. Compare with a clean rebuild from
committed bytes and an intentionally mixed revision control. Reject on
any mixed read, stale write accepted, lost acknowledged edit or changed
neighbor. Require every interruption to recover the expected committed
revision and exact dependent write, with the mixed control detected
even for a leading zero. Record replay work through the second edit.

## study17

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

## study18

# Study 18 · Recovering the reply after a write

## Evidence

Can a reopened writer distinguish a retry from a second doubling? Study 17 found
26 duplicate effects after lost replies. Here the synthetic root publishes the
request key, parent, action, resulting revision and value with the edit. A matching
request returns its saved reply before the stale parent check. Reusing a key with
a different parent or action fails.

**CPU simulation.** From 26 first-write snapshots we stopped the dependent write
at five phases each, including 26 published but unacknowledged roots. We also
stopped at 244 partial byte and 234 partial history boundaries. These are branches
of one fixture, not independent trials.

In 130/130 main and 478/478 partial branches, two retries left exactly one effect
and returned the original result both times. A fresh request added one effect in
608/608. All 1216 conflicts failed and all 608 late retries returned the first
reply without rolling back the second change. Any wrong reply, missing or extra
effect, accepted conflict or neighbor drift fails the gate. We checked whole
roots against clean rebuilds including histories and the following caller.

For the two immediate retries, fixed parents preserved the right state everywhere
but rejected 182/260 main and 478/956 partial calls without returning the result.
Refreshing the parent produced 182 and 478 extra effects respectively. Fixed
parents and receipts each built 390 and 2390 states on those retries. Refresh
built 1300 and 4780. Receipts improved reply recovery with no state savings over
fixed parents.

| Through late retry | Main | Partial |
|---|---:|---:|
| Source states built | 1690 | 7170 |
| Request opens | 910 | 3346 |
| Receipt comparisons | 1092 | 3824 |
| Receipt bytes added | 5355 | 19703 |
| Receipt bytes decoded | 22425 | 78609 |

Totals charge each branch from the interrupted attempt through both conflicts
and the final retry, including abandoned construction and the distinct edit.
Bytes count compact JSON records once per append and again per lookup scan.
Counts exclude setup, oracle checks, controls, container overhead and physical
storage. Opens validate histories. State counts alone cannot predict latency.

**Strongest contrary result.** Keeping only the newest receipt lost 608/608 late
replies despite preserving the correct value. The intervention assumes intact
records, atomic publication, one writer and stable request keys. It covers positive
settings only. Torn roots, concurrent requests and real persistence remain open.

**Separate observation.** In 195 closed repair pairs across 89 issues at one seed,
104 text and 177 mounted strict applications parsed. Only 21 and 32 matched the
reference tree. MeanGen / MaxGen / Cutoffs were 13780.08 / 65499 / 0 and
12162.96 / 58347 / 0 respectively. Fresh totals including setup were 1335201 and
1330712. Known paths, differing rendering, shared cache and 101 excluded returns
limit inference. These aggregates cannot identify retries or verify behavior.
The historical retry join, runtime parity, GPU cost and release gates remain open.

Validate with `python3 -B study18.py` and `python3 -B -m unittest discover -v`.
Six tests passed.

## Teaching exercise

Start at 1. Lose the reply after publishing 2. A different request then publishes
4. Predict the reply and current setting when the first request returns.
Run `python3 -B -m unittest test_study18.Recovery.test_delayed -v`.

The reply reports revision 1 and value 2. The setting stays at 4. The earlier
receipt describes what that request did. Evict it and the old parent can only
trigger a stale rejection in this implementation.

## Next study

Can explicit client acknowledgements bound receipt storage without losing an
outstanding reply? Proposal only, blocked on modeling acknowledgement order.
Compare full retention and newest-only retention with a per-client contiguous
acknowledgement watermark. Keep replies above the watermark and reject retired
sequence numbers. Interleave two clients, delay one early reply, reorder later
acknowledgements and reopen at each retirement boundary. Measure peak and final
bytes including watermarks, lookup work and exact outstanding replies. Reject on
any lost outstanding reply, duplicate effect, accepted retired request or neighbor
change. Require fewer final bytes than full retention after both clients catch up.
Report peak growth during the delay even if final storage falls.

## study19

# Study 19 · Retiring replies across a gap

## Evidence

Can a client retire its old replies safely while another waits? In a CPU
simulation, contiguous retirement recovered every outstanding reply and cut
final storage. **A delayed first reply still pins the entire client history.**

Study 18 supplied the single writer and exact reply check. The new instrument
stores two watermarks and sets of later acknowledgements alongside receipts.
A watermark advances only through consecutive acknowledgements starting at
one. Every arm rejects numbers through its watermark before checking parents.
Full keeps all records, newest keeps the last globally, and prefix drops only
retired records. Maximum deliberately advances across holes.

Three schedules alternated two clients for 2, 8 and 32 writes each. The second
acknowledged immediately. The first acknowledged even numbers immediately,
then odd numbers in descending order. Only explicit acknowledgements count.
At each of 84 acknowledgement boundaries per arm we reopened the image and
decoded saved metadata for independent retries of every prior write. These
are repeated checks on 84 writes per arm, with one synthetic starting value.

| Writes per client | Prefix peak bytes during delay | Prefix final | Full final |
|---:|---:|---:|---:|
| 2 | 87 | 18 | 110 |
| 8 | 256 | 18 | 431 |
| 32 | 1207 | 20 | 2241 |

Longest schedule, including writes and retry probes

| Policy | Peak bytes | Final bytes | Lost / outstanding | Row comparisons | GC scans |
|---|---:|---:|---:|---:|---:|
| Full | 2324 | 2241 | 0/544 | 36080 | 0 |
| Newest | 147 | 64 | 544/544 | 1343 | 0 |
| Prefix | 1207 | 20 | 0/544 | 18056 | 1344 |
| Maximum | 152 | 20 | 496/544 | 128 | 112 |

Each made 4032 watermark checks. Prefix and full returned 588/588 exact
outstanding revision and value pairs across schedules. Each arm refused
2898/2898 retired probes using original and refreshed parents. Any accepted
retired call, retry mutation, missing or wrong outstanding answer, extra
effect, neighbor drift or failure to beat full final bytes rejects prefix.
We compared every event to a clean rebuild including the dependent reader.
Both negative controls fail reply recovery even with correct final values.

The strongest limitation is the 1206 bytes still held just before the last
acknowledgement at 32 writes each. The gap imposes no fixed storage ceiling.
Bytes measure compact JSON including pending numbers and marks, excluding the
common image. Even full records alone took 2158 final bytes. Comparisons count
reverse receipt searches and GC scans count rows inspected for retirement.
Neither prices blob decoding, rewriting, pending set work or physical storage.
We assume atomic snapshots, trusted acknowledgements, sequential issuance and
stable client identities. Concurrent writers and real crash durability are open.

Separately, the observed repair aggregate covers 195 closed pairs over 89 issues
at one seed. Text and mounted strict edits parsed in 104 and 177 cases, with
21 and 32 reference tree matches. MeanGen / MaxGen / Cutoffs were
13780.08 / 65499 / 0 and 12162.96 / 58347 / 0. Known paths, unequal rendering,
shared cache and excluded returns limit comparison. These counts cannot verify
behavior or acknowledgement order. Runtime parity, GPU savings and release
remain unverified.

Validate with `python3 -B study19.py` and `python3 -B -m unittest discover -v`.
Six tests passed.

## Teaching exercise

Starting at 1, alternate three doublings. The first client acknowledges its
second reply, then the other acknowledges its only reply. Predict the result
of retrying the first write. Run
`python3 -B -m unittest test_study19.Retirement.test_gap -v`.

The first client still has a gap at one. Its retry returns revision 1 and
value 2 while the current value stays 8. Closing the gap retires both replies
because the second acknowledgement survived reopening.

## Next study

Can a per-client window of four issued but unretired writes cap retained
records without blocking the other client? Proposal only, blocked on modeling
deferred submissions and fresh parents. Replay the 32-round delay against
unlimited prefix retention. Queue excess first-client intents before execution,
release them in order after catch-up and count queue bytes separately. Measure
peak server and combined bytes, stalled rounds and completed writes by client.
Reject on any wrong reply, duplicate effect, retired acceptance, neighbor drift
or more than four retained records per client. Require all 32 second-client
writes before gap closure, all 64 effects after drain and lower peak server
bytes. Report any shift of storage to the queue.

## study20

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

## study21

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

## study22

# Study 22 · Does a restored target still authorize a queued edit?

## Evidence

Can a queued doubling require uninterrupted target validity while tolerating
neighbor writes? In a serialized CPU simulation, a target generation made 4/4
correct decisions. Value equality and fixed global revision each made 3/4.

Study 21 exposed the restoration failure. We added a counter to its queued
intent and atomic root. Each actual change in target bytes increments it.
A separate same-value write recorded a receipt without advancing either clock.
The writer compares the queued generation at commit and records a conflict
as a consumed sequence with no data change.

We ran four histories once per policy, for 12 deterministic runs. In six
rounds with a four-write window, client one queues writes five and six.
Only five is conditional. Client two increments a neighbor (N), doubles the
target (T) or restores its arrival value (R). The required decision follows
from the intervening events, independently of the stored counter.

| Policy | NN | TR | NT | TN |
|---|---|---|---|---|
| Target generation | Apply | Conflict | Conflict | Conflict |
| Value equality | Apply | Apply | Conflict | Conflict |
| Fixed revision | Conflict | Conflict | Conflict | Conflict |

The candidate applied once on NN and left data and revision intact on 3/3
conflicts. Across policies, 12/12 retained retries returned the same reply
and 24/24 retired retries were refused, once before and once after write six.
No retry changed state. Stable replies also preserved both control errors.

Reject any wrong decision, duplicate effect, changed retry result, counter
drift or mismatch against rebuilt source, token history, dependent reader,
revision and neighbor. Both predicted control errors are required. Injected
duplicate effects, reader corruption and neighbor loss all failed validation.

The strongest counterexample came from suppressing both target increments
on TR. The stale edit applied. The event oracle caught the wrong decision
before checking counter drift. This detector assumes complete publication
of generation updates. Restart, competing writers and real KV reuse remain
untested. No GPU measurement or release gate is credited.

Separately, observed closed repairs covered 223 pairs across 93 issues and
two seeds. Text and mounted strict parses numbered 113 and 196, with 22 and
37 reference tree matches. MeanGen / MaxGen / Cutoffs were 14348.97 / 65499 / 0
and 12289.94 / 58347 / 0. Fresh positions including setup totaled 1402774
and 1397163. Known paths, shared cache, differing rendering and 115 excluded
returns limit inference. These aggregates cannot establish functional repair,
paired decision overlap or the frequency of stale edits.

Validate with `python3 -B study22.py` and `python3 -B -m unittest discover -v`.
Eight tests passed. The synthetic replay needs no external ledger.

## Teaching exercise

Write five captures value 256 at revision and generation 8. The other client
doubles it to 512 and restores 256. Predict the two clocks and whether value
and generation checks agree. Run the following check.

`python3 -B -m unittest test_study22.Replay.test_restoration -v`

Both clocks reach 10. Equality allows another doubling to 512 at revision 11.
Generation 10 differs from the queued 8, so the writer returns a conflict
at revision 10 with value 256.

## Next study

Can recovery detect a rolled-back target counter even when the current
source and reader rebuild perfectly? Proposal only, blocked on a synthetic
restart fixture retaining a separate durable sequence of target changes.
Reopen after each intervening write and before draining the queue. Replace
only the final counter with its arrival value in a faulty snapshot. Compare
trusting the snapshot with reconstructing the counter from committed changes.
Include intact snapshots and neighbor-only traffic. Require the trusting
control to accept the stale restoration and reconstructed decisions to match
all four uninterrupted histories with and without rollback. Reject any lost
neighbor, false refusal, stale effect, duplicate or reader divergence.

## study23

# Study 23 · Recovering a queued edit after counter rollback

## Evidence

Can restart recover target validity when the source and reader are correct but
the saved counter is old? With an intact change journal, reconstruction matched
8/8 uninterrupted decisions. Trusting the snapshot matched 5/8.

We simulated 16 restart sequences on CPU, one per history, snapshot condition
and policy. Each sequence reopened after each of two intervening writes and
again before draining the queue. The snapshot holds source, revision, neighbor,
counter, receipts and queued intents. Reopening rebuilds token history and the
dependent reader. A separate byte stream records revision and both values for
each committed target change, starting from value one. Reconstruction checks
order, continuity and endpoint, then counts changes.

N increments the neighbor, T doubles the target and R restores its arrival
value. The fault sets only the final saved counter to eight. On NN this does
nothing. Study 22 supplied the uninterrupted decisions.

| History | Baseline | Both intact | Trust rollback | Rebuild rollback |
|---|---|---|---|---|
| NN | Apply | Apply | Apply | Apply |
| TR | Conflict | Conflict | Apply | Conflict |
| NT | Conflict | Conflict | Apply | Conflict |
| TN | Conflict | Conflict | Apply | Conflict |

Trust failed on all three actual rollbacks, even when the target still differed
from arrival. The generation policy checks only the counter. Reconstruction
preserved the neighbor and matched canonical data and reader after both queued
writes. Retained retries repeated the reply and retired retries had no effect.

Reject any reconstructed disagreement, false refusal, stale or duplicate effect,
counter drift, lost neighbor or reader divergence. Require stale acceptance on
TR under trusting rollback. Injected retry mutation, neighbor loss and reader
damage each triggered rejection.

The strongest contrary result came from two extra TR probes. Dropping the last
journal entry stopped recovery on endpoint mismatch. Dropping both intervening
entries passed validation and allowed a stale doubling. The journal assumes
complete commits. Serialized bytes simulate persistence. Disk durability,
concurrent writers, actual KV recovery and GPU behavior remain untested.

Separately, observed closed repairs covered 244 pairs across 93 issues and two
seeds. Text and mounted arms had 123 and 217 strict parses, but only 25 and 43
reference tree matches. Fresh positions including extraction were 1804207 and
1798034. MeanGen / MaxGen / Cutoffs were 13956.86 / 65499 / 0 and
11735.54 / 58347 / 0. Known paths, different rendering, shared cache and 119
excluded returns limit inference. Task mixes differed across the restart.
These counts establish neither functional correctness nor rollback frequency.
No release gate cleared.

Validate with `python3 -B study23.py` and `python3 -B -m unittest discover -v`.
Eight tests passed. No external ledger is needed.

## Teaching exercise

A queued doubling saw 256 at generation eight. Another writer changed 256 to
512 and back to 256. The saved counter returns to eight. Predict the target
after the conditional doubling and one unconditional doubling under each policy.

Run `python3 -B -m unittest test_study23.Restart.test_restoration -v`.

Trust allows both writes and ends at 1024. Reconstruction counts two changes,
restores generation ten and refuses the first write. The second ends at 512.

## Next study

Can a journal covering every revision distinguish a missing reversal pair from
legitimate gaps caused by neighbor writes? Proposal only, blocked on a synthetic
journal that also records neighbor commits. Require continuous revision coverage
through the snapshot revision before trusting a reconstructed count. Compare
with the target-only journal on the four histories with intact records and with
each possible single or double deletion among the two intervening writes.
Keep the counter rollback. Require the old control to miss paired loss on TR.
Reject any stale effect, reader divergence or lost neighbor. Require all four
intact decisions to match uninterrupted execution and all twelve incomplete
journals to stop before drain. Report blocked valid edits separately as an
availability cost. This assumes the snapshot revision itself remains correct.

## study24

# Study 24 · Missing commits during restart

## Evidence

Can complete revision coverage expose a lost reversal while accepting intact
neighbor writes? Yes in this CPU simulation with a trusted snapshot revision.

Study 22 supplied uninterrupted decisions and commit transitions. We recorded
both values before and after each revision and verified that projecting target
changes reproduced the study 23 journal. Study 23 supplied restart images with
the counter reset to eight, a no-op on NN. N increments the neighbor, T doubles
the target and R restores its arrival value. Each history ran intact and with
revision nine, ten or both deleted before projection. These are 16 paired
fixtures and 32 recovery attempts. A deleted neighbor leaves no gap visible
to the target-only control.

Both policies matched all four intact decisions. Only NN authorized the edit.
The full journal required consecutive revisions from one through the snapshot,
linked transitions and matching endpoints before counting target changes.

| Missing commits | Target only | All revisions |
|---|---|---|
| NN, any loss | 3 correct applies | 3 blocked |
| TR, either single | 2 blocked | 2 blocked |
| TR, both | 1 stale apply | 1 blocked |
| NT or TN, neighbor alone | 2 correct conflicts | 2 blocked |
| NT or TN, target lost | 4 blocked | 4 blocked |

All 12 incomplete full journals stopped before drain. This stranded 3/3 valid
conditional edits and withheld nine conflict decisions. All twelve following
writes also waited. Reject any missed stop, intact mismatch, stale effect,
duplicate mutation, counter error, reader divergence or neighbor loss in the
full arm. Require the stale paired-loss control. Drained cases checked both
writes against canonical state and exercised retained and retired retries.

The strongest counterexample was one extra TR trial. With both records gone
and the snapshot revision also reset to eight, full recovery admitted a stale
edit. The restored value and journal endpoint agreed. Revision coverage alone
cannot establish freshness. Serialized fixtures leave disk durability,
concurrency, actual KV state and live recovery untested.

Separately, the observed closed repair receipt covered 254 pairs across 93
issues and two seeds. Text and mounted arms parsed 127 and 222 strict edits
but matched 26 and 44 reference trees. Fresh positions including setup were
1824254 and 1817817. MeanGen / MaxGen / Cutoffs were 14311.18 / 65499 / 0
and 12269.24 / 58347 / 0. Known paths, excluded incomplete batches, different
rendering, shared cache and different restart task mixes limit comparisons.
These aggregates establish neither functional success nor recovery quality.
No release gate cleared.

Validate with `python3 -B study24.py` and `python3 -B -m unittest discover -v`.
Six tests passed using public siblings without a ledger.

## Teaching exercise

A queued doubling saw 256. Two commits changed it to 512 and back. Both
records vanish but revision ten survives. Predict which policy reaches the
following unconditional doubling and what value it leaves.

Run `python3 -B -m unittest test_study24.Coverage.test_reversal -v`.

Target-only recovery counts eight changes and permits both doublings, leaving
1024. Full recovery sees eight records for ten revisions and stops at 256.
Uninterrupted execution refuses the first doubling and ends at 512.

## Next study

Can an independently retained committed revision detect a matching rollback
of the snapshot and journal? Proposal only, blocked on a synthetic durable
commit receipt. Compare full coverage alone with a receipt equality check
before drain. Use all four histories with current images and with coherent
prefixes one or two commits behind, including queue and reply state. Keep the
mixed TR fault as a positive control. Require the old arm to admit stale TR,
the new arm to stop every lagging image and all current images to match
uninterrupted decisions, readers and neighbors. Count blocked valid edits.
Separately delay the receipt on current images to measure false stops and
roll it back with the image to expose the independence assumption.

## study25

# Study 25 · Recovery with an independent commit receipt

## Evidence

Can a separately retained revision detect a coherent rollback that passes
study 24 journal coverage? In this simulation it stopped 8/8 old images.
It also stopped 8/8 current images when the receipt lagged.

We serialized a separate increasing revision after each successful write.
We checked that each prefix reopened with its own receipt. The intervention
requires equality after full coverage validation and before issuing any edit.
Reject any lag admitted, any mismatch with uninterrupted current decisions,
readers, retries or neighbors, or failure to reproduce the stale TR control.

N increments a neighbor, T doubles the target and R restores its arrival value.
Each history supplied three paired images. Revision eight held one queued
intent, nine held two and both retained four replies. To score admitted
prefixes we delivered the two missing early acknowledgements and issued only
the conditional edit. Revision ten had closed the gap and drained both edits
during evaluation. Stale means applying despite an uninterrupted conflict.

| Image | Coverage alone | Independent receipt at ten |
|---|---|---|
| Current, 4 | 1 apply, 3 conflicts | Same, all reader checks passed |
| One behind, 4 | 1 stale, 1 valid apply, 2 conflicts | 4 stops |
| Two behind, 4 | 3 stale, 1 valid apply | 4 stops |
| Mixed TR, 1 extra | Stale, final value 1024 | 1 stop |

Mixed TR kept the later queue and replies with revision and log reset to eight.
Uninterrupted TR ended at 512. Both valid lagged NN edits waited despite
unchanged targets. Applying them on old state would still lose neighbor work.

Rolling the receipt back with each prefix reproduced all eight coverage
decisions including four stale applies. Delaying only the receipt by one or
two commits withheld two valid NN edits and six conflicts on current images.
Even a fresh receipt admitted a current NN image with the earlier queue in
one extra fault test. The following write was missing before drain.

These are deterministic fixtures. Independent persistence is assumed.
Disk ordering, concurrency, physical KV recovery and live readers remain open.
Run `python3 -B study25.py` and `python3 -B -m unittest discover -v`.
Six tests passed without a ledger.

Separately, 262 closed live repair pairs across 93 issues and two seeds
produced 128 text and 228 mounted strict parses. Only 26 and 45 matched
reference trees, with 22 shared matches. Fresh positions including setup
were 1839368 and 1832730. MeanGen / MaxGen / Cutoffs were
14490.35 / 65499 / 0 and 12484.87 / 58347 / 0 respectively.
Known paths, shared cache, rendering differences, excluded calls and different
restart task mixes limit attribution. Functional outcomes and recovery were
unmeasured. No release gate cleared.

## Teaching exercise

TR changed 256 to 512 and back. At revision eight the log ends at 256.
Predict the queued decision with receipts ten and eight.

Run `python3 -B -m unittest test_study25.Recovery.test_reversal -v`.

Ten stops recovery because two commits are missing. Eight agrees with the
old log. The rebuilt counter still matches the queued expectation, so the
edit applies even though the intervening changes revoked its authority.

## Next study

Can a receipt detect queue loss between data commits without rejecting
legitimate acknowledgement changes? Proposal only, blocked on a synthetic
event journal. Bind an independent event number and digest to the ordered
queue and reply state after each enqueue and acknowledgement. Compare with
revision equality alone across all four histories. Restore an earlier queue
or earlier replies separately at equal data revision. Include intact cuts
before and after gap closure. Require the old arm to admit the observed NN
queue loss. Reject any admitted substitution, intact stop, missing following
write, changed retry or reader mismatch after replaying the remaining events.
Count extra receipt updates per data commit.

## study26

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

## study27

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

## study28

# Study 28 · An independent event counter

## Evidence

Can a counter detect acknowledged shared rollback while letting interrupted
updates finish? In four synthetic histories of 26 events, the outbox alone
accepted 59/59 stale duplicates after both records rolled back one event at
unchanged revision. The independent counter stopped all 59. All 59 remained
unresolved because neither record retained the missing operation. Both gates
accepted 104/104 intact duplicates and stopped the other 41 adjacent losses
where the revision changed. With a current slot, 59/59 server-only losses
at unchanged revision still repaired exactly.

The caller retries with the same history and event number. First persist the
client slot containing the planned result. Then persist the server snapshot,
log and receipt together. Advance the existing revision receipt on a commit,
then advance the independent event counter before returning the reply.
Readers wait for agreement. A retry can recompute a planned transition from
its predecessor or finish publication from the matching server and slot.

We interrupted immediately before and after each of 357 atomic writes
(104 slots, 104 servers, 45 revisions and 104 counters). Adjacent boundaries
can have identical durable state. All 714/714 retries matched uninterrupted
execution, including replies, retirement, queue order and remaining readers.
Of 714 counter writes across those runs, 610 occurred on retry and 104 before
interruption. A further duplicate wrote nothing. Any acknowledged loss
admitted, intact stop, premature reply, repeated durable effect, blocked
pending retry or reader difference rejects the intervention in this model.

**Strongest contrary evidence.** In a separate substitution control, we paired
each cut with every different server cut from another history at the same
event count and revision. Swapping both records admitted 96/96 wrong states.
A count establishes progress but cannot identify which history made it.
Rolling back the counter too also defeats detection in the queue example.

These are dependent simulations with one writer, deterministic transitions,
ordered atomic storage and a trusted counter outside the rollback domain.
We did not test torn writes, concurrent readers, real restarts or latency.

Separately, the closed live diagnostic observed 298 balanced pairs across
94 issues and two seeds. Text and mounted arms respectively produced 145 and
254 strict parses but only 29 and 51 reference tree matches. Fresh positions
including setup were 1,905,354 and 1,897,869. MeanGen / MaxGen / Cutoffs were
14,943.35 / 65,499 / 0 and 13,090.25 / 65,230 / 0. Known paths, excluded
calls, shared cache, rendering differences and changing restart cohorts limit
inference. Functional correctness and live recovery remain unverified.
No release gate is cleared.

Run `python3 -B study28.py` and `python3 -B -m unittest discover -v`.
Six tests passed.

## Teaching exercise

The queue contains five. The client saves the plan to append six and stops
before the server write. Predict whether a reader can proceed and how many
times six appears after two deliveries.

Run `python3 -B -m unittest test_study28.CounterGate.test_pending_enqueue -v`.

The new slot disagrees with the old server, so the reader waits. The first
retry publishes the queue and advances the counter. The next delivery only
returns the saved reply. The queue contains five then six, once each.

## Next study

Can a digest stored atomically with the independent count reject a different
history at the same position? Proposal only. Bind the count to the server
fingerprint and client slot. Compare with the count alone on the 96 paired
substitutions. Also substitute both records just before counter advancement
to test whether the predecessor digest actually constrains pending retries.
Require zero wrong admissions or premature replies, all 104 intact deliveries,
all 59 shared stops, all 59 server repairs and exact completion on all 714
interrupted runs. Reject any divergence in replies or following readers.
Report added durable bytes, writes and unresolved stops separately.

## Overnight repair comparison · December 12

[Results and exclusion analysis](repairs/OVERNIGHT.md) cover 300 reconciled pairs. Count preparation and partial failures. Require blind functional verification before any quality or release claim.

## Stock Flare alignment check

[Official v0.7.4 subset](repairs/STOCK_074.md). Stock text, custom text and custom KV produced 4, 7 and 10 strict parses out of 12. Inserting only an unambiguous missing file line moved those counts to 8, 8 and 10. Reference matches were 2, 1 and 1 under strict scoring. Treat protocol sensitivity and runtime differences separately. No functional benchmark claim.

## study29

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

## study30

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

## study31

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

## Five functional coding checks

[Results, questions and worked examples](quality5/REVIEW.md). One greedy attempt each. Mounted passed all five, stock four and custom text three under the frozen judge. A separate judge check raised custom text to four. The stock scheduling function reversed an ID tie. Keep judge rejections, formatting and behavior distinct.

## study32

# Study 32 · Recovering a lost edit acknowledgement

## Evidence

Can a caller recover a substituted reply after publication clears preparation?
We simulated one lost acknowledgement per event in four histories of 26 edits.
These 104 cuts share history. We changed the stored reply and recomputed its
checksum. With immediate clearing, study31 refused all 104 retries. Retaining
the length and reply in the atomic counter write recovered 104/104 exactly,
including 56 nulls. The reader replayed the remaining history with zero new
executions of the committed event at both cuts around replacement, 208/208.

Retry rebuilds only the reply and checksum. The original witness, anchor and
reader checks must agree before writing. All 104 variants retaining the old
checksum also recovered. An unrelated checksum failed in a separate control.
Any stale acknowledgement, duplicate effect, mixed fault accepted, changed
suffix or lost rollback protection would falsify the result.

* The next prepare replaces the frame. Older retries produced no writes or
  deliveries at 441 write boundaries across 100 following events.
* All 208 paired reply and request or result changes stopped. All 96 committed
  cross-history swaps stopped. Shared rollback stopped at 59 unchanged and
  41 changed revisions. Server loss alone recovered at all 59 unchanged ones.
* Intact writes matched the control at 461, with 922 successful interruption
  checks. All 253 pending repairs matched. The predecessor suite also retained
  its 506 pending interruption checks and mixed fault refusals.

Keeping the frame added 1,230 logical counter bytes in total, at most 21 per
publication, with zero extra intact writes. One restoration per primary fault
cost 104 slot writes totaling 24,722 bytes. Refusal paid no repair writes.

The strongest counterexample remains joint rollback. Restoring the whole prior
record admitted old state in one test. The anchor must be independent of slot
damage. This serial simulation assumes atomic ordered writes. Physical costs,
real crash recovery, context parity, GPU performance and release remain open.

Separately, observed strict parses were 146 and 254 per 300 text and mounted
repairs. On the 12 stock comparisons, header recovery moved stock and custom
text from 4 and 7 parses to 8 each. Mounted stayed at 10. Runtime and adapter
differences prevent attribution. On five functional tasks mounted passed five
with only two raw modules. Custom text passed three, then four under a separate
judge compatibility check. Its simultaneous edit answer remained invalid
Python. Stock passed four and missed seven tie checks. Recovering a reply
cannot establish whether the edit itself was correct.

Run `python3 -B study32.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Event 18 queues work and returns null. A caller loses the acknowledgement
and finds a different checksummed answer. Predict the writes on retry and
whether a second retry after replacement adds another queue entry.

Run `python3 -B -m unittest test_study32.Recovery.test_null -v`.

The first retry writes the slot once and acknowledges null. The second only
acknowledges. The frame stores four bytes for null plus two for length. The
anchor binds those reply contents to the existing effect. The next prepare
expires that authority even before overwriting the slot.

## Next study

Can a typed simultaneous edit avoid silent target shifts when a Unicode
replacement changes length before a second edit? The observed syntax failure
motivates testing a direct interface. It gives no evidence of offset errors.

After study32 verification, compare sequential application in supplied order
against validating every span on one pinned source and applying from right
to left. Use a separate slice reconstruction oracle. Cross both edit orders,
growth and shrinkage, repeated targets, combining marks and multibyte text.
Include a repeated target where shifted coordinates still match the search.
Reject stale revisions, overlaps and split code point boundaries atomically.

Require exact final bytes and following reader values on every valid fixture,
zero mutations on invalid requests and at least one silent control error
prevented. Any miss falsifies the proposed advantage. Report syntax admission
separately from behavior. Proposal only.

## How to read the five-problem test

Read [the scoring guide](README.md). Correct code inside a single unambiguous Markdown box receives behavioral credit. Keep the score for working without cleanup separate. See the [larger validation proposal](quality5/NEXT.md). No new generation is authorized by that proposal.

## study33

# Study 33 · When the wrong target still matches

## Evidence

Can two edits keep their intended targets when the first changes byte length?
In a synthetic CPU test, checking both ranges on one pinned source (the
unchanged starting revision) and replacing from right to left gave **32/32**
exact files and reader results. Applying in supplied order and checking each
old value against the evolving file gave **16/32** correct, eight refusals
and eight silent errors. A silent error returns success with the wrong file.
In all eight, the reader found the old middle value and a changed neighbor.

Four targets (ASCII, accented letter, letter plus combining accent, emoji)
crossed growth and shrinkage, unique and repeated values, and both orders.
Ranges use UTF-8 byte positions with the end excluded. An independent check
joined character slices left to right. A following reader split the output
into fields and checked the setting, middle value and both neighbors against
fixture values. Study 32 passed eight predecessor tests. Its reply recovery
checks did not test simultaneous addressing.

The strongest counterevidence is that sequential edits were perfect on all
16 rightmost-first requests. The other order failed silently only with repeats
and refused every unique target. We deliberately shifted by one field width.
These paired cases measure a failure mechanism, not its frequency or a gain
over a caller that already sorts correctly.

The pinned method refused 7/7 invalid batches with zero changes to bytes or
revision. These covered stale revision, overlap, either split edge of a
multibyte character, wrong old bytes, malformed replacement and range overflow.
Any valid miss, invalid acceptance or mutation, or zero prevented silent errors
would falsify the claim. Publication here means returning one immutable value.
Only nonempty source spans were tested. No concurrent writes, persistent
storage, model reader, GPU measurement or release verification occurred.

**Observed motivation.** Custom text produced invalid Python on simultaneous
edits. No behavior ran there. Stock and mounted passed 125/125 checks each.
There is no observed model offset error. Across five tasks the counts were

| Setup | Parsed as delivered | Worked as delivered | Worked allowing one box |
|---|---:|---:|---:|
| Stock | 5 | 4 | 4 |
| Custom text | 3 | 2 | 3 |
| Mounted | 2 | 2 | 5 |

Parsing checks syntax only. Bare code and code extracted unchanged from one
Markdown box can both earn full behavioral credit. Separately allowing a
valid sorting idiom in the judge raised custom text to 4/5 allowing a box.
The original scores stand. On 12 repair cases, recovering missing headers
moved stock and custom text from 4 and 7 strict parses to 8 each. Mounted
stayed at 10. Neither parsing nor those mixed runtime and adapter comparisons
establishes a functional advantage.

Run `python3 -B study33.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Start with `a|t|t|t`. Replace byte zero with `axx` and the middle `t` at byte
four with `!`. Predict which value the sequential reader finds in the middle.

Run `python3 -B -m unittest test_study33.Batch.test_shift -v`.

It finds `t`. Growth moves the first copy to byte four, so the old value
check succeeds and produces `axx|!|t|t`. Editing byte four before growth
produces `axx|t|!|t`.

## Next study

Can a pinned writer detect a caller that supplies character indices as byte
offsets when the wrong copy already matches before any edit? Compare today's
byte-only check with requiring an independently selected field and occurrence
to resolve to the same byte range on the pinned source. Freeze intended
targets before converting coordinates. Pair correct and mislabeled requests
after ASCII, accented and emoji prefixes with repeated targets. Include
equal-coordinate controls. Require every correct request to preserve exact
bytes and reader values, every divergent request to stop without publication,
and at least one silent baseline error prevented. Any miss falsifies the
proposal. Shared mistakes in both addresses remain outside this test.

## study34

# Study 34 · When character and byte positions disagree

## Evidence

Can a writer catch the wrong repeated copy before any edit shifts the text?
In a synthetic CPU test the byte-only writer silently changed the wrong copy
in **5 of 8** requests where positions differed. Checking a separately chosen
field and occurrence stopped **8 of 8** before calling the writer. A silent
error means the writer returned success but a reader saw the wrong values.
Both writers produced exact bytes, revision and reader values on **12 of 12**
correct requests and **4 of 4** mislabeled requests with equal positions.

Study 33 checked edits against a pinned source, the unchanged starting revision.
Here each request starts fresh. We froze the intended field and copy and built
the expected fields before converting positions. Each of three prefixes
(`a`, `é`, `🌱`) precedes two fields of six copies of `t`. We targeted the first
or fourth copy in either field. Each of 12 targets got a UTF-8 byte range and
a paired request passing character positions as bytes. The guard finds the
selected copy in the pinned bytes and compares both ends before delegating to
study 33. A reader decodes and splits the returned file and checks every field.

All four ASCII pairs agreed. The baseline already refused three divergent
requests where the old bytes differed. Four silent errors hit an earlier copy
in the same field. One crossed into the preceding field after the emoji.
Most importantly, a separate negative control gave both addresses the same
wrong copy. The guard accepted it. Agreement alone cannot establish intent.

Any correct or equal-position miss, divergent publication or source mutation,
or zero prevented silent errors falsifies the proposal. Publication means
returning a new immutable value. These deliberately repeated one-byte targets
measure a mechanism, not prevalence. No observed model failure establishes
this offset bug. Persistent writes, model readers, KV updates and GPU behavior
remain untested. Release gates remain open.

**Observed context.** On simultaneous edits, custom text produced invalid
Python, so behavior was untested. Stock and mounted each passed 125/125.
Across five tasks the original results were

| Setup | Parsed as delivered | Worked as delivered | Worked allowing one box |
|---|---:|---:|---:|
| Stock | 5 | 4 | 4 |
| Custom text | 3 | 2 | 3 |
| Mounted | 2 | 2 | 5 |

Parsing checks syntax. Bare code and code extracted unchanged from one
Markdown box can earn full behavioral credit. A separate judge compatibility
check allowed a valid sorting idiom and raised custom text to 4/5 allowing a
box. It leaves the original scores intact. On the separate 12 repair pairs,
recovering missing headers brought stock and custom text from 4 and 7 strict
parses to 8 each. Mounted stayed at 10. No behavior ran there. Runtime and
adapter differences prevent attributing these results to the edit protocol.

Run `python3 -B study34.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

In `é|tt`, change the second `t` to `!`. Counting from zero, its character
position is three. Predict what the byte-only writer returns at byte three.

Run `python3 -B -m unittest test_study34.Address.test_wrong_copy -v`.

It returns `é|!t`. The accent makes `é` occupy two UTF-8 bytes. The first
`t` starts at byte three and passes the old-byte check. Selecting the second
copy independently requires byte four and gives `é|t!`.

## Next study

Can a consumer catch a shared addressing mistake before publication when
both addresses select the same wrong setting? Stage edits to two named
settings with identical starting values. Freeze a caller's requested behavior
before selecting addresses. Compare today's agreement check with additionally
running the caller on staged bytes and checking an unrelated caller stays
unchanged. Swap field order and pair correct writes with jointly misdirected
ones. Include a branch where the requested caller masks the change, so its
output alone cannot distinguish the edits. Require every correct file to
publish exactly, every wrong file to stop, and at least one shared mistake
prevented. Any miss falsifies the check. Record masked failures separately.
This is an offline proposal only.

## Release screen · hold

[First and second real pi runs](release/PI.md) disagree. Mounted passed 5/5 then 3/5 against plain pi at 4/5 then 5/5. [Engine baselines](release/BASELINES.md) were encouraging but too small. See the [decision and next gates](release/READINESS.md).

## study35

# Study 35 · When does a caller expose a wrong edit?

## Evidence

Can running two callers catch an edit when both addresses point to the same
wrong setting? **Two callers stopped 8/8 wrong edits and published 8/8 correct
files exactly** in the planned synthetic test. Study 34's agreement check
published all eight wrong files. Agreement means that the field lookup and
byte range locate the same old value. Publication means returning the staged
bytes and new revision. A caller is a function that uses a named setting to
pick a winner.

Both settings initially choose the last candidate on equal scores. Before
choosing addresses we fixed the requested winner and the unrelated caller's
unchanged winner. We crossed two field orders with two requested names and
paired each correct write with a write to the other name. An independent
named replacement supplied the exact file for scoring only.

| Wrong edits stopped | Agreement | Requested caller added | Both added |
|---|---:|---:|---:|
| Both see ties | 0/4 | 4/4 | 4/4 |
| Requested change masked by unequal scores | 0/4 | 0/4 | 4/4 |
| Extra stress test, neither sees a tie | 0/4 | 0/4 | 0/4 |

Every arm returned all four correct files exactly per row. Any incorrect
publication, missed correct file or zero prevented errors falsifies the
planned check. It passed the first two rows only. The last row falsifies
general protection even with two callers. When scores differ, the higher
score wins under either policy. All four bad files still give the wrong
winner on a later tie. These are repeated fixtures, not prevalence estimates.

The tie case reflects an observed stock failure on 7/124 job checks. Stock
picked the larger index on exact ties. There is no evidence an address error
caused it. Across five tasks, stock, custom text and mounted replies parsed
as delivered on 5, 3 and 2 tasks and worked as delivered on 4, 2 and 2.
Allowing unchanged extraction from one Markdown box gave 4, 3 and 5 passes.
Bare and boxed code can both earn full behavioral credit. Separately, allowing
a valid sorting idiom in the judge raised custom text to 4/5 with extraction.
Original scores stand.

In the separate 12 repair pairs, strict application and parsing gave 4, 7
and 10 successes in the same order. Header recovery gave 8, 8 and 10.
Even the larger closed repair sample measured parsing and structure only.
Runtime and adapter differences limit attribution. No model, persistent file,
KV update or GPU was tested here. Release gates remain open.

Run `python3 -B study35.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Start with `jobs=last|routes=last`. Jobs should prefer the first candidate
on ties. Both addresses instead change routes to first. Jobs scores are
(3, 2) and routes scores are (2, 2). Predict which caller stops publication.

Run `python3 -B -m unittest test_study35.Publication.test_neighbor -v`.

Jobs still chooses the first candidate on score alone. Routes now chooses
the first instead of the second, so the unchanged-neighbor check stops it.

## Next study

Can a verifier select an informative input before trusting a direct edit?
For each caller, run its original policy and a deliberately reversed policy
on a fixed pool of inputs. Choose the first input where winners differ, then
check the staged file against independently frozen expected winners. Compare
with taking the first input unconditionally at the same staged call count.
Use the four missed edits, their correct partners and held-out three-way
ties including ties below the maximum. Include pools with no distinguishing
input and require an explicit unresolved result there. Require exact
publication of every correct covered case, rejection of every wrong covered
case and fewer wrong publications than the control. Any miss or silent pass
without coverage falsifies the proposal. Count selection calls separately.
Offline proposal only.

## study36

# Study 36 · Which input can expose a wrong edit?

## Evidence

Can selecting a test input prevent wrong direct edits at equal staged work?
**With both callers covered, selection rejected 8/8 wrong edits and returned
8/8 correct files exactly. Taking the first input published all eight wrong
files.** A caller uses a setting to pick a winning index. Coverage means its
original and reversed tie rules pick different winners on some available
input. A staged call runs on the proposed file before publication, which here
means returning the new bytes and revision in memory.

We replayed the four missed writes and four correct partners from study 35.
Both addresses agree even when they point to the wrong setting. The requested
setting should switch from last to first on ties. Its neighbor should stay
last. Each row reuses those eight writes with a different pair of fixed pools.
The new three-candidate pools include a tie below the maximum, a split maximum
and a three-way maximum. These are synthetic trials, not independent issues.

We froze expected indices by hand for both roles. Selection compares original
and reversed winners in order, stopping at the first difference per caller.
Only scoring sees the exact reference file. Both methods run two staged calls
per write even after a mismatch. Without coverage we charge the first input
for the missing check and withhold the file regardless of the answers.

| Pool | Wrong returned, first / selected | Exact, first / selected | Extra calls |
|---|---:|---:|---:|
| Original plus ties | 4 / 0 | 4 / 4 | 64 |
| Held-out triples | 4 / 0 | 4 / 4 | 80 |
| Neither covered | 4 / 0 | 4 / 0 | 64 |
| Requested only | 0 / 0 | 4 / 0 | 48 |

Each outcome column has four opportunities per method per row. Each method
spent 16 staged calls per row. Extra calls are selection alone, zero for the
control. Any covered miss, failure to reduce wrong returns on covered cases,
or silent pass without coverage would falsify the proposal. None occurred.

The strongest counterexample to broader usefulness is the last row. The
first input alone separated all eight writes. Selection reported unresolved
on all eight, just as when neither caller was covered. It forfeited four good
writes and failed to classify four visible errors as errors. Across both
uncovered rows all 16 decisions remained unresolved. No speed claim follows.

The observed motivation was a stock tie reversal on 7/124 job checks. Its
cause need not involve addressing. Across five tasks, stock, custom text and
mounted answers parsed as delivered on 5, 3 and 2 and worked as delivered on
4, 2 and 2. Allowing extraction of one Markdown box without changing its code
gave 4, 3 and 5 behavioral passes. Bare and boxed solutions can both earn full
credit. A separate judge compatibility check allowed a valid sorting idiom
and raised custom text with extraction to 4/5. Primary scores stand.

On 12 separate repair pairs strict application and parsing gave 4, 7 and 10
successes in that order. Header recovery gave 8, 8 and 10. The larger closed
repair sample also measured structure without execution. Runtime and adapter
differences limit attribution. No live edit, KV update, GPU measurement or
release gate was validated here.

Run `python3 -B study36.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Predict which input selection takes from (2, 2, 4), (3, 3, 3), (1, 4, 4).
Indices start at zero. The requested rule should now prefer the first winner.

Run `python3 -B -m unittest test_study36.Verification.test_lower_tie -v`.

The second input wins selection. Both rules return index 2 on the first
input because the tied scores lose. On the second, last returns 2 and first
returns 0. Four selection calls suffice to expose the difference.

## Next study

Can a visible contradiction justify rejection before full coverage without
authorizing a partially checked edit? Compare mismatch-first rejection with
the current coverage-first rule on the same partial pools and their mirror.
Add unchanged writes and writes changing both fields so that either caller
alone can miss an error. Freeze expected winners and exact bytes independently.
Keep two staged calls and identical selection work. Require rejection of every
visible mismatch, unresolved status on all remaining incomplete checks and
unchanged results on fully covered pairs. Any partial publication, false
rejection of a correct file or failure to reduce unresolved wrong writes
falsifies the intervention. Offline proposal only.

## Larger real pi test

[50 tasks across three setups](release/FIFTY.md). Both selected configurations solved 50/50 after the public correction opportunity. Plain pi solved 49/50. Mounted took 22.5% longer at the median on common successes. The only extra success also occurred with selected text. Separate selection, execution and user experience. Keep the timing gate open.

## study37

# Study 37 · When one caller can rule out an edit

## Evidence

Can one visible error justify rejection before both settings are tested?
**With one setting covered, checking mismatches first reduced unresolved
wrong writes from 24/24 to 8/24. Neither rule returned any of the 32 files.**
A caller picks a winning index using one setting. Coverage means at least one
available input changes winner when that setting's tie rule is reversed.
Unresolved means we withhold the file without declaring it wrong.

We ran 80 paired synthetic trials. Each of five input pools reused two field
orders, two requested fields and four writes. Each write changed the requested
field, its neighbor, neither or both. Only the requested field should switch
from last to first on ties. We froze expected winners and complete file bytes
separately. Only scoring used the reference file and revision.

Study 36 withheld judgment whenever coverage was incomplete. We instead reject
a wrong winner even then. Both rules share the same selection and two calls on
the proposed file, using the first input when selection finds no useful tie.
Publication means returning the staged bytes and revision in memory.

| Coverage | Wrong unresolved before / after of 12 | Selection calls per arm |
|---|---:|---:|
| Both, pairs | 0 / 0 | 128 |
| Both, triples | 0 / 0 | 160 |
| Neither | 12 / 12 | 128 |
| Requested only | 12 / 4 | 96 |
| Neighbor only | 12 / 4 | 96 |

Each arm used 32 staged calls per row. Both returned all eight exact files and
rejected all 24 wrong writes under full coverage. Across incomplete trials the
new rule rejected all 16 visible errors and left the other 32 unresolved,
including 12 correct writes. Any partial return, false rejection, missed
visible error, other incomplete decision, changed full decision or failure to
reduce unresolved errors would falsify the proposal.

The strongest limit is zero additional correct publications. Even with one
useful test, changing both fields escaped the requested check and unchanged
writes escaped the neighbor check. These are repeated fixtures. The experiment
measures classification only.

Observed motivation came from seven tie errors in 124 stock job checks.
Across five tasks, stock, custom text and mounted replies parsed as delivered
on 5, 3 and 2 and worked as delivered on 4, 2 and 2. Allowing extraction of a
single Markdown box gave 4, 3 and 5 behavioral passes. Bare and boxed code
can both earn full credit. A separate judge compatibility change allowed a
valid sort key and raised custom text to 4/5 after extraction. Primary scores
stand.

On 12 separate repair pairs, strict application and parsing scored 4, 7 and
10 in that order. Header recovery gave 8, 8 and 10. The larger closed sample
also checked structure without execution. Runtime and adapter differences
prevent attribution. No live repair, GPU cost, KV update or release gate was
verified here.

Run `python3 -B study37.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Both fields still prefer last. The requested caller sees (2, 2) and the
neighbor sees (4, 1, 1). Predict the decision if we change neither field.
What if we change both?

Run `python3 -B -m unittest test_study37.Verification.test_partial -v`.

With neither changed, the requested winner is index 1 instead of 0. Reject.
With both changed, index 0 is correct for the requested caller. The neighbor
also picks 0 under either rule because 4 wins outright. Its unintended change
remains invisible, so withhold judgment.

## Next study

Can a direct edit contract expose the eight hidden errors without knowing
the finished file? Before staging, bind the required field and permitted
change scope to the parent revision. Compare mismatch-first alone with the
same checks plus rejection for a missing required change or an altered
protected field. Replay the partial pairs and include legal length changes
that shift the neighbor's byte position. Compare field contents by name.
Accept only if all eight hidden errors become rejections with no correct
rejection, no incomplete publication and unchanged fully covered outcomes.
Any violation falsifies the intervention. Count extra bytes inspected.
Offline proposal only.

## study38

# Study 38 · Checking what an edit was allowed to change

## Evidence

Can a rule fixed before writing catch hidden errors without the finished file?
**It rejected 8/8 previously unresolved errors among 24 wrong writes with
one field covered.** A field is covered when a test can distinguish its two
tie rules. Unresolved means withholding a file without calling it wrong.

We replayed 80 synthetic pairs from study 37. Five test pools each used two
field orders, two requested fields and four writes changing neither field,
either one or both. The control rejects a wrong winner first and returns a
file only with both fields covered and both winners correct. The added rule
binds the original revision and bytes, requested name and protected name
before staging a private write. The requested value must change and the
protected value must stay equal by name. Only scoring uses the finished file.

| Fields covered | Pairs | Wrong rejected before / after | Correct returned by both |
|---|---:|---:|---:|
| Both | 32 | 24 / 24 | 8 |
| Requested only | 16 | 8 / 12 | 0 |
| Protected only | 16 | 8 / 12 | 0 |
| Neither | 16 | 0 / 12 | 0 |

A missed hidden error, any correct rejection, any incomplete return or any
changed fully covered outcome would falsify the proposal. None occurred.
Both rules withheld 12 correct files. Ten correct edits moved the protected
field by one byte across the five pools. The added parser read 3,440 bytes
of input, 1,376 on the two partial pools. We count each parent and staged
file once per trial, including unchanged writes. This excludes shared checks
and measures logical input, without measuring memory traffic or latency.

**Separate negative result.** In one extra fully covered trial both rules
returned reordered fields. Both winners were right but the bytes differed
from the reference. Checking named values cannot guarantee an exact edit.
Also, with only two legal values, any change determines the new value.
The repeated fixtures establish no general repair rate or extra correct returns.

Observed motivation includes seven tie errors in 124 stock job checks.
Across five tasks, stock, custom text and mounted code parsed as delivered
on 5, 3 and 2 and worked as delivered on 4, 2 and 2. Allowing one Markdown
box gave 4, 3 and 5 behavioral passes. Bare and extracted code can earn full
credit. A separate judge compatibility fix accepted a valid sort key and
raised custom text to 4/5 after extraction. Original scores stand.

In the same arm order, strict application and parsing scored 4, 7 and 10
of 12 repairs. Header recovery gave 8, 8 and 10. The larger 300-pair sample
recorded 146 and 254 strict parses for custom text and mounts. Neither
repair comparison tested behavior. Runtime and adapter differences limit
attribution. No live edit, GPU performance, memory update or release gate
was verified here.

Run `python3 -B study38.py` and `python3 -B -m unittest discover -v`.

## Teaching exercise

Start with `jobs=last|routes=last`. Only jobs should switch to first.
Jobs sees tied scores (2, 2). Routes sees (4, 1, 1). Predict both decisions
if both switch to first.

Run `python3 -B -m unittest test_study38.Verification.test_partial -v`.

The control withholds judgment. Jobs picks the expected first item and
routes picks the unique maximum under either rule. The contract rejects
because routes changed. Moving routes one byte right alone is legal.

## Next study

Can a direct writer preserve exact surrounding bytes while allowing a
replacement to grow or shrink? Bind the prefix and suffix outside the
requested value to the parent before staging. Compare against the named
contract on the 80 pairs plus whole-field swaps in both orders and legal
reverse edits with independently frozen expected bytes. Keep caller checks.
Require rejection of every swap, exact returns on all fully covered legal
edits, no incomplete returns and unchanged original decisions. Any violation
falsifies the proposal. Count additional bytes compared. Offline proposal only.

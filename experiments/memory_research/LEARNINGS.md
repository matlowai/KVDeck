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

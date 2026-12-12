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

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

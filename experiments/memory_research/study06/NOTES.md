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

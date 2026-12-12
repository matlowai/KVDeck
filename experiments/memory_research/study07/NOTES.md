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
